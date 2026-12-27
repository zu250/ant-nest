"""SQLite-backed budget manager implementing the LLM gateway ``CallMeter``.

Before each provider attempt the manager reserves a conservative USD/token
amount inside one SQLite transaction (including spent ledger costs plus active
reservations), preventing concurrent tasks from bypassing the goal budget. On
success the ticket enriches the call record with the actual cost/price snapshot;
the gateway writes the ledger row and then calls ``finalize`` to link the
reservation to that row. On provider failure the reservation is released.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime, timedelta
from decimal import ROUND_UP, Decimal

from ant_nest.budget.pricing import PricingTable, USD_QUANTUM
from ant_nest.config import Settings
from ant_nest.errors import BudgetExceededError, ConflictError, NotFoundError
from ant_nest.providers.base import LLMRequest
from ant_nest.providers.gateway import GatewayContext
from ant_nest.schemas import BudgetState, LLMCallRecord, utc_now
from ant_nest.storage import (
    BudgetReservation,
    Database,
    GoalRepository,
    LLMCallRepository,
    ReservationRepository,
    ReservationStatus,
)
from ant_nest.token_stats import is_cloud_provider

REQUEST_OVERHEAD_TOKENS = 16
MESSAGE_OVERHEAD_TOKENS = 8
TOOL_OVERHEAD_TOKENS = 16
_LOCAL_PROVIDER = "ollama"


def _estimate_text_tokens(text: str) -> int:
    """Conservative character-based estimate: ~4 ASCII chars or 1 CJK char per token."""
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii = len(text) - ascii_chars
    return (ascii_chars + 3) // 4 + non_ascii


def estimate_prompt_tokens(request: LLMRequest) -> int:
    """Estimate input tokens with message/tool overhead and a 10% safety margin."""
    tokens = REQUEST_OVERHEAD_TOKENS
    for message in request.messages:
        tokens += MESSAGE_OVERHEAD_TOKENS + _estimate_text_tokens(message.content or "")
        for call in message.tool_calls:
            arguments = json.dumps(call.arguments, ensure_ascii=False, sort_keys=True, default=str)
            tokens += MESSAGE_OVERHEAD_TOKENS + _estimate_text_tokens(f"{call.name} {arguments}")
    for tool in request.tools:
        parameters = json.dumps(tool.parameters, ensure_ascii=False, sort_keys=True, default=str)
        tokens += TOOL_OVERHEAD_TOKENS + _estimate_text_tokens(
            f"{tool.name} {tool.description} {parameters}"
        )
    if request.json_schema is not None:
        schema = json.dumps(request.json_schema, ensure_ascii=False, sort_keys=True, default=str)
        tokens += _estimate_text_tokens(schema)
    return max(1, tokens + tokens // 10)


def estimate_request_tokens(request: LLMRequest) -> int:
    """Worst-case token reservation: estimated prompt + requested output cap."""
    return estimate_prompt_tokens(request) + request.max_tokens


class BudgetReservationTicket:
    """Handle for one active budget reservation created by :class:`BudgetManager`."""

    def __init__(self, manager: "BudgetManager", reservation: BudgetReservation) -> None:
        self._manager = manager
        self.reservation = reservation

    async def settle(self, record: LLMCallRecord) -> LLMCallRecord:
        """Attach the actual cost and price snapshot (computed before ledger write)."""
        cost, snapshot = self._manager.pricing.cost_for(
            provider=record.provider,
            model=record.model,
            usage=record.usage,
            started_at=record.started_at,
            duration_ms=record.duration_ms,
        )
        return record.model_copy(update={"cost": cost, "price_snapshot": snapshot})

    async def finalize(self, record: LLMCallRecord) -> None:
        """Link the persisted ledger row to the reservation (called after write)."""
        await self._manager.finalize_reservation(self.reservation.id, record.id)

    async def release(self) -> None:
        await self._manager.release_reservation(self.reservation.id)


class BudgetManager:
    """Reserve, settle and summarize USD/token budgets for goals."""

    def __init__(
        self,
        settings: Settings,
        db: Database,
        *,
        pricing: PricingTable | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._settings = settings
        self._db = db
        self._pricing = pricing if pricing is not None else PricingTable.from_file(settings.pricing_file)
        self._clock = clock or utc_now
        self._goals = GoalRepository(db)
        self._llm_calls = LLMCallRepository(db)
        self._reservations = ReservationRepository(db)

    @property
    def pricing(self) -> PricingTable:
        return self._pricing

    def _reservation_ttl(self) -> timedelta:
        seconds = max(60.0, float(self._settings.llm_timeout_seconds) + 60.0)
        return timedelta(seconds=seconds)

    def _estimate_reservation_usd(
        self, *, provider: str, model: str, prompt_tokens: int, output_tokens: int
    ) -> Decimal:
        if provider == _LOCAL_PROVIDER:
            rate = self._pricing.config.local_compute.usd_per_hour
            timeout = Decimal(str(self._settings.llm_timeout_seconds))
            return (rate * timeout / Decimal(3600)).quantize(USD_QUANTUM, rounding=ROUND_UP)
        miss_max, output_max = self._pricing.max_unit_prices(model)
        denominator = Decimal(self._pricing.config.price_unit_tokens)
        amount = (
            Decimal(prompt_tokens) * miss_max + Decimal(output_tokens) * output_max
        ) / denominator
        return amount.quantize(USD_QUANTUM, rounding=ROUND_UP)

    async def reserve(
        self, *, context: GatewayContext, request: LLMRequest, provider: str
    ) -> BudgetReservationTicket:
        now = self._clock()
        prompt_tokens = estimate_prompt_tokens(request)
        amount_tokens = prompt_tokens + request.max_tokens
        amount_usd = self._estimate_reservation_usd(
            provider=provider,
            model=request.model,
            prompt_tokens=prompt_tokens,
            output_tokens=request.max_tokens,
        )
        async with self._db.transaction():
            await self._reservations.release_expired(now)
            goal = await self._goals.get(context.goal_id)
            if goal is None:
                raise NotFoundError(f"目标不存在: {context.goal_id}")
            if goal.is_terminal:
                raise BudgetExceededError(
                    f"目标已结束（{goal.status.value}），不能继续调用模型。",
                    details={"goal_id": goal.id, "reason": "goal_terminal", "status": goal.status.value},
                )
            calls = await self._llm_calls.list_by_goal(goal.id)
            active = await self._reservations.list_active(goal.id)
            spent_usd = sum((record.cost.total_cost_usd for record in calls), Decimal("0"))
            spent_tokens = sum(record.usage.total_tokens for record in calls)
            reserved_usd = sum((item.amount_usd for item in active), Decimal("0"))
            reserved_tokens = sum(item.amount_tokens for item in active)

            if goal.budget_usd > 0:
                remaining = max(Decimal("0"), goal.budget_usd - spent_usd - reserved_usd)
                if amount_usd > remaining:
                    raise BudgetExceededError(
                        f"美元预算不足：已用 ${spent_usd}，已预留 ${reserved_usd}，"
                        f"本次预计 ${amount_usd}，剩余 ${remaining}，预算 ${goal.budget_usd}。",
                        details={
                            "scope": "usd",
                            "goal_id": goal.id,
                            "budget_usd": str(goal.budget_usd),
                            "spent_usd": str(spent_usd),
                            "reserved_usd": str(reserved_usd),
                            "requested_usd": str(amount_usd),
                            "remaining_usd": str(remaining),
                        },
                    )
            if goal.token_budget > 0:
                remaining_tokens = max(0, goal.token_budget - spent_tokens - reserved_tokens)
                if amount_tokens > remaining_tokens:
                    raise BudgetExceededError(
                        f"Token 预算不足：已用 {spent_tokens}，已预留 {reserved_tokens}，"
                        f"本次预计 {amount_tokens}，剩余 {remaining_tokens}，预算 {goal.token_budget}。",
                        details={
                            "scope": "tokens",
                            "goal_id": goal.id,
                            "budget_tokens": goal.token_budget,
                            "spent_tokens": spent_tokens,
                            "reserved_tokens": reserved_tokens,
                            "requested_tokens": amount_tokens,
                            "remaining_tokens": remaining_tokens,
                        },
                    )
            if is_cloud_provider(provider):
                api_used = await self._api_calls_used(goal.id)
                api_cap = goal.api_call_budget
                if api_cap > 0 and api_used >= api_cap:
                    raise BudgetExceededError(
                        f"云端 API 调用预算已用尽：已用 {api_used} 次，本目标上限 {api_cap} 次。"
                        "需要继续时请由用户明确增加 API 调用预算。",
                        details={
                            "scope": "api_calls",
                            "goal_id": goal.id,
                            "api_call_budget": api_cap,
                            "api_calls_used": api_used,
                            "requested_calls": 1,
                        },
                    )
                await self._increment_api_calls(goal.id, api_used, now)
            reservation = BudgetReservation(
                goal_id=context.goal_id,
                task_id=context.task_id,
                run_id=context.run_id,
                purpose=context.purpose,
                amount_usd=amount_usd,
                amount_tokens=amount_tokens,
                created_at=now,
                updated_at=now,
                expires_at=now + self._reservation_ttl(),
            )
            await self._reservations.create(reservation)
        return BudgetReservationTicket(self, reservation)

    async def _api_calls_used(self, goal_id: str) -> int:
        row = await self._db.fetchone(
            "SELECT used FROM api_call_usage WHERE goal_id = ?", (goal_id,)
        )
        return int(row["used"]) if row is not None else 0

    async def _increment_api_calls(self, goal_id: str, used: int, now: datetime) -> None:
        if used == 0:
            await self._db.execute(
                "INSERT INTO api_call_usage (goal_id, used, updated_at) VALUES (?, 1, ?)",
                (goal_id, now.isoformat()),
            )
        else:
            await self._db.execute(
                "UPDATE api_call_usage SET used = used + 1, updated_at = ? WHERE goal_id = ?",
                (now.isoformat(), goal_id),
            )

    async def finalize_reservation(self, reservation_id: str, llm_call_id: str) -> None:
        reservation = await self._reservations.get(reservation_id)
        if reservation is None or reservation.status is not ReservationStatus.ACTIVE:
            return
        try:
            await self._reservations.settle(
                reservation_id, llm_call_id=llm_call_id, now=self._clock()
            )
        except ConflictError:
            return

    async def release_reservation(self, reservation_id: str) -> None:
        reservation = await self._reservations.get(reservation_id)
        if reservation is None or reservation.status is not ReservationStatus.ACTIVE:
            return
        try:
            await self._reservations.release(reservation_id, now=self._clock())
        except ConflictError:
            return

    async def budget_state(self, goal_id: str) -> BudgetState:
        """Return budget/spent/reserved snapshot for one goal after releasing expired holds."""
        now = self._clock()
        async with self._db.transaction():
            await self._reservations.release_expired(now)
            goal = await self._goals.get(goal_id)
            if goal is None:
                raise NotFoundError(f"目标不存在: {goal_id}")
            calls = await self._llm_calls.list_by_goal(goal_id)
            active = await self._reservations.list_active(goal_id)
            api_used = await self._api_calls_used(goal_id)
        return BudgetState(
            goal_id=goal_id,
            budget_usd=goal.budget_usd,
            token_budget=goal.token_budget,
            spent_usd=sum((record.cost.total_cost_usd for record in calls), Decimal("0")),
            reserved_usd=sum((item.amount_usd for item in active), Decimal("0")),
            spent_tokens=sum(record.usage.total_tokens for record in calls),
            reserved_tokens=sum(item.amount_tokens for item in active),
            api_call_budget=goal.api_call_budget,
            api_calls_used=api_used,
        )


__all__ = [
    "REQUEST_OVERHEAD_TOKENS",
    "MESSAGE_OVERHEAD_TOKENS",
    "TOOL_OVERHEAD_TOKENS",
    "estimate_prompt_tokens",
    "estimate_request_tokens",
    "BudgetReservationTicket",
    "BudgetManager",
]
