"""Tests for pricing, cost accounting, budget reservations and budget guards."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from ant_nest.budget import (
    BudgetManager,
    PricingTable,
    estimate_prompt_tokens,
    estimate_request_tokens,
)
from ant_nest.config import Settings
from ant_nest.core import NestEngine
from ant_nest.errors import BudgetExceededError, ConfigError, TransientProviderError
from ant_nest.providers import (
    ChatMessage,
    ChatProvider,
    FinishReason,
    GatewayContext,
    LLMGateway,
    LLMRequest,
    LLMResponse,
    MessageRole,
    RetryPolicy,
)
from ant_nest.providers.router import ModelRouter
from ant_nest.queen import Queen
from ant_nest.schemas import (
    Goal,
    GoalCreate,
    GoalStatus,
    LLMCallStatus,
    LLMPurpose,
    TokenUsage,
)
from ant_nest.storage import (
    Database,
    GoalRepository,
    LLMCallRepository,
    ReservationRepository,
    ReservationStatus,
)
from ant_nest.workers import WorkerExecutor

ROOT = Path(__file__).resolve().parents[2]
REAL_PRICING = ROOT / "config" / "pricing.json"


def _pricing_data(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "schema_version": 1,
        "effective_date": "2026-01-01",
        "currency": "USD",
        "price_unit_tokens": 1_000_000,
        "source": "test",
        "notes": "test",
        "peak_windows_utc": [
            {"start": "01:00", "end": "04:00"},
            {"start": "06:00", "end": "10:00"},
        ],
        "peak_weekdays": [0, 1, 2, 3, 4],
        "holiday_calendar_complete_years": [],
        "holiday_dates": [],
        "models": {
            "deepseek-flash": {
                "input_cache_hit": {"peak": "0.006", "off_peak": "0.003"},
                "input_cache_miss": {"peak": "0.30", "off_peak": "0.15"},
                "output": {"peak": "1.20", "off_peak": "0.60"},
            },
            "deepseek-v4-pro": {
                "input_cache_hit": {"peak": "0.044", "off_peak": "0.022"},
                "input_cache_miss": {"peak": "1.32", "off_peak": "0.66"},
                "output": {"peak": "3.96", "off_peak": "1.98"},
            },
        },
        "local_compute": {"usd_per_hour": "0", "notes": "test"},
    }
    data.update(overrides)
    return data


def _utc(year: int, month: int, day: int, hour: int, minute: int = 0, second: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)


class ScriptedProvider(ChatProvider):
    def __init__(self, name: str, outcomes: Sequence[Any]) -> None:
        self.name = name
        self._outcomes = list(outcomes)
        self.calls = 0

    async def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        if not self._outcomes:
            raise AssertionError("ScriptedProvider 没有剩余结果")
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _response(
    *,
    provider: str = "deepseek",
    model: str = "deepseek-flash",
    content: str = '{"ok": true}',
    usage: TokenUsage | None = None,
) -> LLMResponse:
    return LLMResponse(
        provider=provider,
        model=model,
        content=content,
        finish_reason=FinishReason.STOP,
        usage=usage if usage is not None else TokenUsage(input_tokens=1000, cached_input_tokens=200, output_tokens=500),
        request_id="req_budget",
        latency_ms=5,
    )


async def _noop_sleep(_: float) -> None:
    return None


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    data: dict[str, Any] = {
        "data_dir": tmp_path / "data",
        "llm_timeout_seconds": 30.0,
        "provider_max_retries": 0,
        "provider_backoff_base_seconds": 0.01,
        "provider_backoff_max_seconds": 0.05,
        "allow_cloud_workers": True,
    }
    data.update(overrides)
    return Settings(_env_file=None, **data)


def _gateway(provider: ChatProvider, meter: BudgetManager, calls: LLMCallRepository) -> LLMGateway:
    return LLMGateway(
        provider,
        llm_calls=calls,
        meter=meter,
        retry_policy=RetryPolicy(max_retries=0, backoff_base_seconds=0.01, backoff_max_seconds=0.05),
        sleep=_noop_sleep,
        random_fn=lambda: 0.0,
    )


def _request(max_tokens: int = 128, content: str = "你好") -> LLMRequest:
    return LLMRequest(
        model="deepseek-flash",
        messages=[ChatMessage(role=MessageRole.USER, content=content)],
        max_tokens=max_tokens,
    )


# ------------------------------------------------------------------ pricing
def test_real_pricing_file_peak_windows_and_timezones() -> None:
    table = PricingTable.from_file(REAL_PRICING)
    assert {"deepseek-flash", "deepseek-v4-pro"} <= set(table.config.models)
    assert table.config.price_unit_tokens == 1_000_000
    assert table.config.currency == "USD"

    monday = _utc(2026, 1, 5, 0)
    assert monday.weekday() == 0
    assert table.is_peak(monday.replace(hour=2)) is True
    assert table.is_peak(monday.replace(hour=5)) is False
    assert table.is_peak(monday.replace(hour=6)) is True
    assert table.is_peak(monday.replace(hour=9, minute=59, second=59)) is True
    assert table.is_peak(monday.replace(hour=10)) is False
    # 2026-01-09 is Friday; 2026-01-10 is Saturday.
    assert table.is_peak(_utc(2026, 1, 9, 10)) is False
    assert table.is_peak(_utc(2026, 1, 10, 2)) is False
    # 10:00+08:00 equals 02:00 UTC on Monday.
    shanghai = timezone(timedelta(hours=8))
    assert table.is_peak(datetime(2026, 1, 5, 10, 0, tzinfo=shanghai)) is True
    with pytest.raises(ValueError, match="时区"):
        table.is_peak(datetime(2026, 1, 5, 2, 0))


def test_holiday_exclusion_requires_complete_year_calendar() -> None:
    base = _pricing_data(
        peak_weekdays=list(range(7)),
        peak_windows_utc=[{"start": "11:00", "end": "13:00"}],
        holiday_dates=["2026-10-01"],
    )
    moment = _utc(2026, 10, 1, 12)
    # Year 2026 is not declared complete -> conservative peak pricing.
    assert PricingTable.from_dict(base).is_peak(moment) is True

    complete = _pricing_data(
        peak_weekdays=list(range(7)),
        peak_windows_utc=[{"start": "11:00", "end": "13:00"}],
        holiday_dates=["2026-10-01"],
        holiday_calendar_complete_years=[2026],
    )
    table = PricingTable.from_dict(complete)
    assert table.is_peak(moment) is False
    # 2027 is not a complete-calendar year, so the same holiday rule is ignored.
    assert table.is_peak(_utc(2027, 10, 1, 12)) is True
    # Ordinary days remain peak inside the window.
    assert table.is_peak(_utc(2026, 10, 2, 12)) is True


def test_cost_calculation_cache_hit_miss_and_tariffs() -> None:
    table = PricingTable.from_file(REAL_PRICING)
    usage = TokenUsage(input_tokens=1000, cached_input_tokens=200, output_tokens=500)

    peak_cost, peak_snapshot = table.cost_for(
        provider="deepseek",
        model="deepseek-flash",
        usage=usage,
        started_at=_utc(2026, 1, 5, 2),
    )
    assert peak_cost.api_cost_usd == Decimal("0.0008412")
    assert peak_cost.compute_cost_usd == Decimal("0")
    assert peak_cost.total_cost_usd == peak_cost.api_cost_usd
    assert peak_snapshot["kind"] == "api"
    assert peak_snapshot["tariff"] == "peak"
    assert peak_snapshot["unit_prices"] == {
        "input_cache_hit": "0.006",
        "input_cache_miss": "0.30",
        "output": "1.20",
    }
    assert peak_snapshot["tokens"] == {
        "input": 1000,
        "cached_input": 200,
        "uncached_input": 800,
        "output": 500,
    }

    off_cost, off_snapshot = table.cost_for(
        provider="deepseek",
        model="deepseek-flash",
        usage=usage,
        started_at=_utc(2026, 1, 5, 5),
    )
    assert off_cost.api_cost_usd == Decimal("0.0004206")
    assert off_snapshot["tariff"] == "off_peak"
    assert off_snapshot["unit_prices"]["output"] == "0.60"

    with pytest.raises(ConfigError, match="missing-model"):
        table.cost_for(
            provider="deepseek",
            model="missing-model",
            usage=usage,
            started_at=_utc(2026, 1, 5, 2),
        )


def test_local_compute_cost_and_invalid_configuration(tmp_path: Path) -> None:
    table = PricingTable.from_dict(
        _pricing_data(local_compute={"usd_per_hour": "3.6", "notes": "test"})
    )
    cost, snapshot = table.cost_for(
        provider="ollama",
        model="qwen3:4b",
        usage=TokenUsage(input_tokens=10, output_tokens=5),
        started_at=_utc(2026, 1, 5, 2),
        duration_ms=60_000,
    )
    assert cost.api_cost_usd == Decimal("0")
    # 60 seconds at $3.60/hour = $0.06; no API charge.
    assert cost.compute_cost_usd == Decimal("0.06")
    assert cost.total_cost_usd == Decimal("0.06")
    assert snapshot["kind"] == "local_compute"
    assert snapshot["duration_ms"] == 60_000

    with pytest.raises(ConfigError):
        PricingTable.from_dict({**_pricing_data(), "schema_version": 2})
    with pytest.raises(ConfigError):
        PricingTable.from_dict(
            {**_pricing_data(), "peak_windows_utc": [{"start": "25:00", "end": "26:00"}]}
        )
    with pytest.raises(ConfigError):
        PricingTable.from_dict({**_pricing_data(), "models": {}})
    bad = tmp_path / "bad_pricing.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError, match="JSON"):
        PricingTable.from_file(bad)


def test_token_estimation_is_conservative_and_monotonic() -> None:
    short = _request(max_tokens=256, content="hi")
    longer = _request(max_tokens=256, content="你好世界 " * 50)
    short_prompt = estimate_prompt_tokens(short)
    longer_prompt = estimate_prompt_tokens(longer)
    assert short_prompt >= 1
    assert longer_prompt > short_prompt
    assert estimate_request_tokens(longer) == longer_prompt + 256
    # Chinese characters are estimated at roughly one token each (conservative).
    chinese = _request(max_tokens=1, content="你好世界")
    assert estimate_prompt_tokens(chinese) >= 4


# ------------------------------------------------------------------ manager + gateway
async def test_manager_reserves_settles_and_records_actual_cost(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    pricing = PricingTable.from_dict(_pricing_data())
    db = Database(":memory:")
    await db.initialize()
    try:
        goal = await GoalRepository(db).create(
            Goal(prompt="预算测试", title="预算测试", budget_usd=Decimal("1.00"))
        )
        provider = ScriptedProvider(
            "deepseek",
            [_response(usage=TokenUsage(input_tokens=1000, cached_input_tokens=200, output_tokens=500))],
        )
        calls = LLMCallRepository(db)
        manager = BudgetManager(settings, db, pricing=pricing)
        gateway = _gateway(provider, manager, calls)
        context = GatewayContext(goal_id=goal.id, purpose=LLMPurpose.QUEEN_PLAN)

        response = await gateway.complete(_request(), context=context)

        assert provider.calls == 1
        assert response.content == '{"ok": true}'
        records = await calls.list_by_goal(goal.id)
        assert len(records) == 1
        record = records[0]
        expected_cost, _ = pricing.cost_for(
            provider="deepseek",
            model="deepseek-flash",
            usage=record.usage,
            started_at=record.started_at,
            duration_ms=record.duration_ms,
        )
        assert record.cost == expected_cost
        assert record.cost.api_cost_usd > 0
        assert record.price_snapshot is not None
        assert record.price_snapshot["kind"] == "api"

        reservations = await ReservationRepository(db).list_by_goal(goal.id)
        assert len(reservations) == 1
        assert reservations[0].status is ReservationStatus.SETTLED
        assert reservations[0].llm_call_id == record.id
        assert reservations[0].purpose is LLMPurpose.QUEEN_PLAN
        assert reservations[0].amount_usd > 0

        state = await manager.budget_state(goal.id)
        assert state.spent_usd == record.cost.total_cost_usd
        assert state.spent_tokens == 1500
        assert state.reserved_usd == 0 and state.reserved_tokens == 0
        assert state.remaining_usd == Decimal("1.00") - record.cost.total_cost_usd
    finally:
        await db.close()


async def test_manager_rejects_exceeded_usd_budget_before_provider_call(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    pricing = PricingTable.from_dict(_pricing_data())
    db = Database(":memory:")
    await db.initialize()
    try:
        goal = await GoalRepository(db).create(
            Goal(prompt="预算测试", title="预算测试", budget_usd=Decimal("0.00000001"))
        )
        provider = ScriptedProvider("deepseek", [_response()])
        calls = LLMCallRepository(db)
        manager = BudgetManager(settings, db, pricing=pricing)
        gateway = _gateway(provider, manager, calls)
        context = GatewayContext(goal_id=goal.id, purpose=LLMPurpose.QUEEN_PLAN)

        with pytest.raises(BudgetExceededError) as excinfo:
            await gateway.complete(_request(), context=context)

        error = excinfo.value
        assert error.code == "budget_exceeded"
        assert error.details["scope"] == "usd"
        assert Decimal(error.details["requested_usd"]) > Decimal(error.details["remaining_usd"])
        assert provider.calls == 0
        assert await calls.list_by_goal(goal.id) == []
        assert await ReservationRepository(db).list_by_goal(goal.id) == []
    finally:
        await db.close()


async def test_manager_enforces_cloud_api_call_budget_and_tracks_local_separately(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    pricing = PricingTable.from_dict(_pricing_data())
    db = Database(":memory:")
    await db.initialize()
    try:
        goal = await GoalRepository(db).create(
            Goal(prompt="API 预算", title="API 预算", api_call_budget=1)
        )
        provider = ScriptedProvider("deepseek", [_response(), _response()])
        calls = LLMCallRepository(db)
        manager = BudgetManager(settings, db, pricing=pricing)
        gateway = _gateway(provider, manager, calls)
        context = GatewayContext(goal_id=goal.id, purpose=LLMPurpose.QUEEN_PLAN)

        await gateway.complete(_request(), context=context)
        state = await manager.budget_state(goal.id)
        assert state.api_calls_used == 1
        with pytest.raises(BudgetExceededError) as error:
            await gateway.complete(_request(), context=context)
        assert error.value.details["scope"] == "api_calls"
        assert provider.calls == 1

        local_goal = await GoalRepository(db).create(
            Goal(prompt="本地预算", title="本地预算", api_call_budget=1)
        )
        local_provider = ScriptedProvider("ollama", [
            _response(provider="ollama", model="qwen2.5:3b"),
            _response(provider="ollama", model="qwen2.5:3b"),
        ])
        local_gateway = _gateway(local_provider, manager, calls)
        local_context = GatewayContext(goal_id=local_goal.id, purpose=LLMPurpose.WORKER_EXECUTE)
        await local_gateway.complete(_request(), context=local_context)
        await local_gateway.complete(_request(), context=local_context)
        assert local_provider.calls == 2
        assert (await manager.budget_state(local_goal.id)).api_calls_used == 0
    finally:
        await db.close()


async def test_active_reservation_blocks_token_budget_until_released(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    pricing = PricingTable.from_dict(_pricing_data())
    request = _request(max_tokens=128)
    amount = estimate_request_tokens(request)
    db = Database(":memory:")
    await db.initialize()
    try:
        goal = await GoalRepository(db).create(
            Goal(
                prompt="Token 预算测试",
                title="Token 预算测试",
                budget_usd=Decimal("0"),
                token_budget=amount,
            )
        )
        manager = BudgetManager(settings, db, pricing=pricing)
        context = GatewayContext(goal_id=goal.id, purpose=LLMPurpose.QUEEN_PLAN)

        ticket = await manager.reserve(context=context, request=request, provider="deepseek")
        state = await manager.budget_state(goal.id)
        assert state.spent_tokens == 0
        assert state.reserved_tokens == amount
        assert state.remaining_tokens == 0

        with pytest.raises(BudgetExceededError) as excinfo:
            await manager.reserve(context=context, request=request, provider="deepseek")
        assert excinfo.value.details["scope"] == "tokens"
        assert excinfo.value.details["requested_tokens"] == amount

        await ticket.release()
        state = await manager.budget_state(goal.id)
        assert state.reserved_tokens == 0
        assert state.remaining_tokens == amount

        second = await manager.reserve(context=context, request=request, provider="deepseek")
        await second.release()
    finally:
        await db.close()


async def test_failed_provider_call_releases_reservation_and_records_zero_cost(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    pricing = PricingTable.from_dict(_pricing_data())
    db = Database(":memory:")
    await db.initialize()
    try:
        goal = await GoalRepository(db).create(
            Goal(prompt="失败测试", title="失败测试", budget_usd=Decimal("1.00"))
        )
        provider = ScriptedProvider(
            "deepseek",
            [TransientProviderError("暂时不可用", provider="deepseek", model="deepseek-flash")],
        )
        calls = LLMCallRepository(db)
        manager = BudgetManager(settings, db, pricing=pricing)
        gateway = _gateway(provider, manager, calls)
        context = GatewayContext(goal_id=goal.id, purpose=LLMPurpose.QUEEN_PLAN)

        with pytest.raises(TransientProviderError):
            await gateway.complete(_request(), context=context)

        assert provider.calls == 1
        records = await calls.list_by_goal(goal.id)
        assert len(records) == 1
        assert records[0].status is LLMCallStatus.FAILED
        assert records[0].cost.total_cost_usd == Decimal("0")
        reservations = await ReservationRepository(db).list_by_goal(goal.id)
        assert len(reservations) == 1
        assert reservations[0].status is ReservationStatus.RELEASED
        state = await manager.budget_state(goal.id)
        assert state.spent_usd == Decimal("0")
        assert state.reserved_usd == Decimal("0") and state.reserved_tokens == 0
    finally:
        await db.close()


async def test_engine_pauses_goal_when_planning_budget_is_insufficient(tmp_path: Path) -> None:
    settings = _settings(tmp_path, max_local_workers=0, max_cloud_workers=1)
    pricing = PricingTable.from_dict(_pricing_data())
    db = Database(":memory:")
    await db.initialize()
    try:
        provider = ScriptedProvider("deepseek", [])
        calls = LLMCallRepository(db)
        manager = BudgetManager(settings, db, pricing=pricing)
        gateway = _gateway(provider, manager, calls)
        router = ModelRouter(settings, cloud_gateway=gateway, local_gateway=None)
        engine = NestEngine(
            settings=settings,
            db=db,
            queen=Queen(gateway, settings),
            worker_executor=WorkerExecutor(settings),
            router=router,
        )

        result = await engine.run_goal(
            GoalCreate(
                prompt="做一件小事",
                title="预算测试",
                budget_usd=Decimal("0.00000001"),
                allow_cloud_workers=True,
            )
        )

        assert result.goal.status is GoalStatus.PAUSED
        assert result.goal.error_code == "budget_exceeded"
        assert "预算不足" in (result.goal.pause_reason or "")
        assert result.final_path is None
        assert provider.calls == 0
        assert await calls.list_by_goal(result.goal.id) == []
        assert await ReservationRepository(db).list_by_goal(result.goal.id) == []
    finally:
        await db.close()
