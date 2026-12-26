"""Tests for the LLM gateway: retry policy, ledger writes, meter hooks."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import pytest
from pydantic import ValidationError

from ant_nest.config import load_settings
from ant_nest.errors import (
    AuthenticationError,
    BudgetExceededError,
    OutputParseError,
    RateLimitError,
    TransientProviderError,
)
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
from ant_nest.schemas import (
    CostBreakdown,
    Goal,
    LLMCallRecord,
    LLMCallStatus,
    LLMPurpose,
    TokenUsage,
)
from ant_nest.storage import Database, GoalRepository, LLMCallRepository


class ScriptedProvider(ChatProvider):
    name = "scripted"

    def __init__(self, outcomes: list[Any]) -> None:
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


class RecordingLedger:
    def __init__(self) -> None:
        self.records: list[LLMCallRecord] = []

    async def create(self, record: LLMCallRecord) -> LLMCallRecord:
        self.records.append(record)
        return record


class FakeTicket:
    def __init__(self, meter: "FakeMeter", ticket_id: int) -> None:
        self._meter = meter
        self.ticket_id = ticket_id

    async def settle(self, record: LLMCallRecord) -> LLMCallRecord:
        self._meter.events.append(("settle", self.ticket_id))
        return record.model_copy(
            update={
                "cost": CostBreakdown(api_cost_usd=Decimal("0.0123")),
                "price_snapshot": {"schema_version": 1},
            }
        )

    async def release(self) -> None:
        self._meter.events.append(("release", self.ticket_id))


class FakeMeter:
    def __init__(self, *, reject: bool = False) -> None:
        self.events: list[tuple[Any, ...]] = []
        self._reject = reject
        self._next_ticket = 0

    async def reserve(
        self, *, context: GatewayContext, request: LLMRequest, provider: str
    ) -> FakeTicket:
        self.events.append(("reserve", context.goal_id, provider))
        if self._reject:
            raise BudgetExceededError("预算不足")
        self._next_ticket += 1
        return FakeTicket(self, self._next_ticket)


def _request(model: str = "deepseek-flash") -> LLMRequest:
    return LLMRequest(
        model=model,
        messages=[ChatMessage(role=MessageRole.USER, content="你好")],
        max_tokens=128,
    )


def _response(
    *,
    model: str = "deepseek-flash",
    content: str = "ok",
    request_id: str = "req_1",
) -> LLMResponse:
    return LLMResponse(
        provider="scripted",
        model=model,
        content=content,
        finish_reason=FinishReason.STOP,
        usage=TokenUsage(
            input_tokens=10, cached_input_tokens=2, output_tokens=5
        ),
        request_id=request_id,
        latency_ms=5,
        raw_usage={"prompt_tokens": 10},
    )


def _context() -> GatewayContext:
    return GatewayContext(goal_id="g_demo", purpose=LLMPurpose.QUEEN_PLAN)


def _sleep_recorder() -> tuple[list[float], Any]:
    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    return delays, fake_sleep


# ------------------------------------------------------------------ contracts
def test_gateway_context_and_retry_policy() -> None:
    worker = GatewayContext(
        goal_id="g_demo",
        purpose=LLMPurpose.WORKER_EXECUTE,
        task_id="tsk_1",
        run_id="run_1",
    )
    assert worker.run_id == "run_1"
    with pytest.raises(ValidationError, match="task_id"):
        GatewayContext(
            goal_id="g_demo",
            purpose=LLMPurpose.WORKER_EXECUTE,
            run_id="run_1",
        )
    with pytest.raises(ValidationError):
        GatewayContext(goal_id="g_demo", purpose="unknown")  # type: ignore[arg-type]

    policy = RetryPolicy(
        max_retries=2,
        backoff_base_seconds=1.0,
        backoff_max_seconds=5.0,
        jitter_ratio=0.2,
    )
    assert policy.delay_seconds(0, random_value=0.5) == pytest.approx(1.1)
    assert policy.delay_seconds(1, random_value=0.5) == pytest.approx(2.2)
    assert policy.delay_seconds(5, random_value=1.0) == pytest.approx(5.0)
    assert policy.delay_seconds(0, retry_after_seconds=3.5, random_value=1.0) == 3.5
    assert policy.delay_seconds(0, retry_after_seconds=-2) == 0.0
    assert policy.delay_seconds(0, random_value=-1.0) == pytest.approx(1.0)

    defaults = RetryPolicy()
    assert (defaults.max_retries, defaults.backoff_base_seconds) == (2, 1.0)
    assert defaults.backoff_max_seconds == 30.0

    with pytest.raises(ValueError, match="retry_index"):
        policy.delay_seconds(-1)
    with pytest.raises(ValidationError):
        RetryPolicy(backoff_base_seconds=10.0, backoff_max_seconds=5.0)
    with pytest.raises(ValidationError):
        RetryPolicy(jitter_ratio=1.5)
    with pytest.raises(ValidationError):
        RetryPolicy(max_retries=6)


# ------------------------------------------------------------------ ledger integration
async def test_success_writes_full_ledger_row() -> None:
    db = Database(":memory:")
    await db.initialize()
    try:
        goal = await GoalRepository(db).create(
            Goal(prompt="测试目标", title="测试目标")
        )
        calls = LLMCallRepository(db)
        provider = ScriptedProvider([_response(model="deepseek-flash")])
        gateway = LLMGateway(provider, llm_calls=calls)

        response = await gateway.complete(
            _request(), context=GatewayContext(goal_id=goal.id, purpose=LLMPurpose.QUEEN_PLAN)
        )

        assert response.content == "ok"
        assert provider.calls == 1
        records = await calls.list_by_goal(goal.id)
        assert len(records) == 1
        record = records[0]
        assert record.status is LLMCallStatus.SUCCEEDED
        assert record.purpose is LLMPurpose.QUEEN_PLAN
        assert record.provider == "scripted"
        assert record.model == "deepseek-flash"
        assert record.task_id is None and record.run_id is None
        assert record.usage.input_tokens == 10
        assert record.usage.cached_input_tokens == 2
        assert record.usage.output_tokens == 5
        assert record.usage.total_tokens == 15
        assert record.cost.total_cost_usd == Decimal("0")
        assert record.request_id == "req_1"
        assert record.raw_usage == {"prompt_tokens": 10}
        assert record.duration_ms is not None and record.duration_ms >= 0
        assert record.finished_at is not None and record.finished_at >= record.started_at
    finally:
        await db.close()


async def test_transient_errors_retry_with_backoff_and_retry_after() -> None:
    provider = ScriptedProvider(
        [
            TransientProviderError("短暂错误", provider="scripted", model="deepseek-flash"),
            RateLimitError(
                "触发限流",
                provider="scripted",
                model="deepseek-flash",
                retry_after_seconds=3.0,
            ),
            _response(),
        ]
    )
    ledger = RecordingLedger()
    delays, fake_sleep = _sleep_recorder()
    gateway = LLMGateway(
        provider,
        llm_calls=ledger,  # type: ignore[arg-type]
        retry_policy=RetryPolicy(
            max_retries=2,
            backoff_base_seconds=1.0,
            backoff_max_seconds=30.0,
            jitter_ratio=0.2,
        ),
        sleep=fake_sleep,
        random_fn=lambda: 0.5,
    )

    result = await gateway.complete(_request(), context=_context())

    assert result.content == "ok"
    assert provider.calls == 3
    assert delays[0] == pytest.approx(1.1)
    assert delays[1] == 3.0
    assert [record.status for record in ledger.records] == [
        LLMCallStatus.FAILED,
        LLMCallStatus.FAILED,
        LLMCallStatus.SUCCEEDED,
    ]
    assert [record.error_code for record in ledger.records[:2]] == [
        "provider_transient_error",
        "provider_rate_limited",
    ]
    assert ledger.records[0].error_message == "短暂错误"
    assert ledger.records[1].error_message == "触发限流"
    assert ledger.records[0].usage.total_tokens == 0
    assert ledger.records[0].request_id is None
    assert ledger.records[2].usage.total_tokens == 15


async def test_retry_exhaustion_raises_last_error_and_records_every_attempt() -> None:
    errors = [TransientProviderError(f"e{index}") for index in (1, 2, 3)]
    provider = ScriptedProvider(list(errors))
    ledger = RecordingLedger()
    delays, fake_sleep = _sleep_recorder()
    gateway = LLMGateway(
        provider,
        llm_calls=ledger,  # type: ignore[arg-type]
        retry_policy=RetryPolicy(
            max_retries=2,
            backoff_base_seconds=1.0,
            backoff_max_seconds=30.0,
            jitter_ratio=0.2,
        ),
        sleep=fake_sleep,
        random_fn=lambda: 0.0,
    )

    with pytest.raises(TransientProviderError, match="e3"):
        await gateway.complete(_request(), context=_context())

    assert provider.calls == 3
    assert delays == [1.0, 2.0]
    assert len(ledger.records) == 3
    assert all(record.status is LLMCallStatus.FAILED for record in ledger.records)
    assert [record.error_message for record in ledger.records] == ["e1", "e2", "e3"]

    # max_retries=0 makes even a retryable error single-shot.
    provider_zero = ScriptedProvider([TransientProviderError("once"), _response()])
    delays_zero, sleep_zero = _sleep_recorder()
    gateway_zero = LLMGateway(
        provider_zero,
        retry_policy=RetryPolicy(max_retries=0),
        sleep=sleep_zero,
        random_fn=lambda: 0.0,
    )
    with pytest.raises(TransientProviderError, match="once"):
        await gateway_zero.complete(_request(), context=_context())
    assert provider_zero.calls == 1
    assert delays_zero == []


@pytest.mark.parametrize(
    ("outcome", "expected_code"),
    [
        (AuthenticationError("bad key"), "provider_auth_error"),
        (OutputParseError("bad json"), "output_parse_error"),
        (RuntimeError("boom"), "unexpected_runtimeerror"),
    ],
)
async def test_non_retryable_errors_fail_immediately(
    outcome: BaseException, expected_code: str
) -> None:
    provider = ScriptedProvider([outcome, _response()])
    ledger = RecordingLedger()
    delays, fake_sleep = _sleep_recorder()
    gateway = LLMGateway(
        provider,
        llm_calls=ledger,  # type: ignore[arg-type]
        retry_policy=RetryPolicy(max_retries=3),
        sleep=fake_sleep,
        random_fn=lambda: 0.0,
    )

    with pytest.raises(type(outcome)):
        await gateway.complete(_request(), context=_context())

    assert provider.calls == 1
    assert delays == []
    assert len(ledger.records) == 1
    record = ledger.records[0]
    assert record.status is LLMCallStatus.FAILED
    assert record.error_code == expected_code
    assert record.usage.total_tokens == 0


# ------------------------------------------------------------------ meter hooks
async def test_meter_reserves_releases_and_settles_per_attempt() -> None:
    meter = FakeMeter()
    ledger = RecordingLedger()
    provider = ScriptedProvider([TransientProviderError("temp"), _response()])
    delays, fake_sleep = _sleep_recorder()
    gateway = LLMGateway(
        provider,
        llm_calls=ledger,  # type: ignore[arg-type]
        meter=meter,
        retry_policy=RetryPolicy(max_retries=1, jitter_ratio=0.0),
        sleep=fake_sleep,
        random_fn=lambda: 0.0,
    )

    result = await gateway.complete(_request(), context=_context())

    assert result.content == "ok"
    assert meter.events == [
        ("reserve", "g_demo", "scripted"),
        ("release", 1),
        ("reserve", "g_demo", "scripted"),
        ("settle", 2),
    ]
    assert len(delays) == 1
    assert [record.status for record in ledger.records] == [
        LLMCallStatus.FAILED,
        LLMCallStatus.SUCCEEDED,
    ]
    assert ledger.records[0].cost.total_cost_usd == Decimal("0")
    assert ledger.records[0].price_snapshot is None
    assert ledger.records[1].cost.api_cost_usd == Decimal("0.0123")
    assert ledger.records[1].price_snapshot == {"schema_version": 1}
    assert ledger.records[1].usage.total_tokens == 15


async def test_budget_denial_stops_before_provider_call() -> None:
    meter = FakeMeter(reject=True)
    ledger = RecordingLedger()
    provider = ScriptedProvider([_response()])
    gateway = LLMGateway(
        provider,
        llm_calls=ledger,  # type: ignore[arg-type]
        meter=meter,
    )

    with pytest.raises(BudgetExceededError, match="预算不足"):
        await gateway.complete(_request(), context=_context())

    assert provider.calls == 0
    assert ledger.records == []
    assert meter.events == [("reserve", "g_demo", "scripted")]


# ------------------------------------------------------------------ wiring
async def test_from_settings_uses_retry_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANT_PROVIDER_MAX_RETRIES", "1")
    monkeypatch.setenv("ANT_PROVIDER_BACKOFF_BASE_SECONDS", "0.5")
    monkeypatch.setenv("ANT_PROVIDER_BACKOFF_MAX_SECONDS", "4.0")
    settings = load_settings(env_file=None)

    provider = ScriptedProvider([TransientProviderError("temp"), _response()])
    delays, fake_sleep = _sleep_recorder()
    gateway = LLMGateway.from_settings(
        settings,
        provider,
        sleep=fake_sleep,
        random_fn=lambda: 0.0,
    )
    assert gateway.provider_name == "scripted"

    result = await gateway.complete(_request(), context=_context())

    assert result.content == "ok"
    assert provider.calls == 2
    assert delays == [0.5]
