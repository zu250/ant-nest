"""Unified LLM gateway: bounded retries, optional budget metering and ledger.

A provider performs one network attempt. The gateway wraps that attempt with:

* a goal/task/run context used by the usage ledger and budget hooks;
* bounded retries for retryable provider errors (exponential backoff + jitter,
  honouring ``Retry-After``);
* one ``llm_calls`` ledger row per actual provider attempt (success or failure);
* an optional :class:`CallMeter` hook (implemented by the token/budget manager)
  that reserves budget before an attempt and settles the actual cost afterwards.
  After the success ledger row is written, a ticket's optional ``finalize`` hook
  links the reservation to that row. ``OutputParseError`` and permanent provider
  errors are not retried here; callers handle them at task/validation level.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any, Protocol

from pydantic import Field, model_validator

from ant_nest.config import Settings
from ant_nest.errors import ProviderError
from ant_nest.providers.base import (
    ChatProvider,
    DeltaCallback,
    LLMRequest,
    LLMResponse,
)
from ant_nest.providers.queues import ModelRequestGate
from ant_nest.schemas import (
    LLMCallRecord,
    LLMCallStatus,
    LLMPurpose,
)
from ant_nest.schemas.common import AntModel, Identifier, utc_now
from ant_nest.storage.repositories import LLMCallRepository


class GatewayContext(AntModel):
    """Correlation context required for ledger writes and budget hooks."""

    goal_id: Identifier
    purpose: LLMPurpose
    task_id: Identifier | None = None
    run_id: Identifier | None = None

    @model_validator(mode="after")
    def _check_worker_context(self) -> "GatewayContext":
        if self.run_id is not None and self.task_id is None:
            raise ValueError("设置 run_id 时必须同时设置 task_id")
        return self


class RetryPolicy(AntModel):
    """Bounded retry/backoff policy for retryable provider errors."""

    max_retries: int = Field(default=2, ge=0, le=5)
    backoff_base_seconds: float = Field(default=1.0, gt=0.0)
    backoff_max_seconds: float = Field(default=30.0, gt=0.0)
    jitter_ratio: float = Field(default=0.2, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_bounds(self) -> "RetryPolicy":
        if self.backoff_max_seconds < self.backoff_base_seconds:
            raise ValueError(
                "backoff_max_seconds 必须大于等于 backoff_base_seconds"
            )
        return self

    def delay_seconds(
        self,
        retry_index: int,
        *,
        retry_after_seconds: float | None = None,
        random_value: float = 0.0,
    ) -> float:
        """Compute the wait before retry ``retry_index`` (0-based).

        ``Retry-After`` from the provider takes precedence and is used as-is
        (clamped to non-negative). Otherwise exponential backoff is capped at
        ``backoff_max_seconds`` and augmented by a jitter fraction using
        ``random_value`` in ``[0, 1]``.
        """
        if retry_index < 0:
            raise ValueError("retry_index 不能为负数")
        if retry_after_seconds is not None:
            return max(0.0, float(retry_after_seconds))
        base_delay = min(
            self.backoff_max_seconds,
            self.backoff_base_seconds * (2 ** retry_index),
        )
        bounded_random = min(1.0, max(0.0, random_value))
        jitter = base_delay * self.jitter_ratio * bounded_random
        return min(self.backoff_max_seconds, base_delay + jitter)


class ReservationTicket(Protocol):
    """Budget reservation handle returned by :class:`CallMeter.reserve`."""

    async def settle(self, record: LLMCallRecord) -> LLMCallRecord:
        """Attach actual cost/price snapshot to a successful call record."""
        ...

    async def finalize(self, record: LLMCallRecord) -> None:
        """Optional post-ledger hook linking a settled reservation to its call row."""
        ...

    async def release(self) -> None:
        """Release the reservation after a failed provider attempt."""
        ...


class CallMeter(Protocol):
    """Hook implemented by the token/budget manager (phase 7)."""

    async def reserve(
        self,
        *,
        context: GatewayContext,
        request: LLMRequest,
        provider: str,
    ) -> ReservationTicket:
        """Reserve budget before an actual provider call; may raise BudgetExceededError."""
        ...


_Sleeper = Callable[[float], Awaitable[None]]
_RandomFn = Callable[[], float]


def _monotonic_finish(started_at: datetime) -> datetime:
    """Never let a wall-clock adjustment make finished_at precede started_at."""
    now = utc_now()
    return now if now >= started_at else started_at


class LLMGateway:
    """Single entry point for all model calls made by Queen, workers and validators."""

    def __init__(
        self,
        provider: ChatProvider,
        *,
        llm_calls: LLMCallRepository | None = None,
        meter: CallMeter | None = None,
        retry_policy: RetryPolicy | None = None,
        sleep: _Sleeper | None = None,
        random_fn: _RandomFn | None = None,
        request_gate: ModelRequestGate | None = None,
    ) -> None:
        self._provider = provider
        self._llm_calls = llm_calls
        self._meter = meter
        self._retry_policy = retry_policy or RetryPolicy()
        self._sleep: _Sleeper = sleep or asyncio.sleep
        self._random_fn: _RandomFn = random_fn or random.random
        self._request_gate = request_gate

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        provider: ChatProvider,
        *,
        llm_calls: LLMCallRepository | None = None,
        meter: CallMeter | None = None,
        sleep: _Sleeper | None = None,
        random_fn: _RandomFn | None = None,
        jitter_ratio: float = 0.2,
        request_gate: ModelRequestGate | None = None,
    ) -> "LLMGateway":
        policy = RetryPolicy(
            max_retries=settings.provider_max_retries,
            backoff_base_seconds=settings.provider_backoff_base_seconds,
            backoff_max_seconds=settings.provider_backoff_max_seconds,
            jitter_ratio=jitter_ratio,
        )
        return cls(
            provider,
            llm_calls=llm_calls,
            meter=meter,
            retry_policy=policy,
            sleep=sleep,
            random_fn=random_fn,
            request_gate=request_gate,
        )

    @property
    def provider_name(self) -> str:
        return self._provider.name

    @property
    def request_gate(self) -> ModelRequestGate | None:
        return self._request_gate

    async def aclose(self) -> None:
        await self._provider.aclose()

    async def complete(
        self, request: LLMRequest, *, context: GatewayContext,
        on_delta: DeltaCallback | None = None,
    ) -> LLMResponse:
        """Call the provider with bounded retries and ledger/meter integration."""
        max_attempts = self._retry_policy.max_retries + 1
        for attempt_index in range(max_attempts):
            ticket: ReservationTicket | None = None
            retry_delay: float | None = None
            stream_emitted = False

            async def _emit_delta(text: str) -> None:
                nonlocal stream_emitted
                stream_emitted = True
                assert on_delta is not None
                await on_delta(text)

            permit = (
                self._request_gate.permit(provider=self._provider.name, model=request.model)
                if self._request_gate is not None
                else None
            )
            if permit is not None:
                await permit.__aenter__()
            try:
                if self._meter is not None:
                    ticket = await self._meter.reserve(
                        context=context,
                        request=request,
                        provider=self._provider.name,
                    )

                started_at = utc_now()
                started_perf = time.perf_counter()
                try:
                    if on_delta is not None:
                        response = await self._provider.complete_stream(request, _emit_delta)
                    else:
                        response = await self._provider.complete(request)
                except Exception as exc:
                    finished_at = _monotonic_finish(started_at)
                    duration_ms = _duration_ms(started_perf)
                    if ticket is not None:
                        await ticket.release()
                    await self._write_record(
                        self._failure_record(
                            context=context,
                            request=request,
                            exc=exc,
                            started_at=started_at,
                            finished_at=finished_at,
                            duration_ms=duration_ms,
                            attempt_no=attempt_index + 1,
                            stream_emitted=stream_emitted,
                        )
                    )
                    if not self._can_retry(exc, attempt_index) or (
                        on_delta is not None and stream_emitted
                    ):
                        raise
                    retry_delay = self._retry_policy.delay_seconds(
                        attempt_index,
                        retry_after_seconds=(
                            exc.retry_after_seconds
                            if isinstance(exc, ProviderError)
                            else None
                        ),
                        random_value=self._random_fn(),
                    )
                else:
                    finished_at = _monotonic_finish(started_at)
                    duration_ms = _duration_ms(started_perf)
                    record = LLMCallRecord(
                        goal_id=context.goal_id,
                        task_id=context.task_id,
                        run_id=context.run_id,
                        purpose=context.purpose,
                        status=LLMCallStatus.SUCCEEDED,
                        provider=self._provider.name,
                        model=response.model,
                        usage=response.usage,
                        raw_usage=response.raw_usage,
                        request_id=response.request_id,
                        attempt_no=attempt_index + 1,
                        started_at=started_at,
                        finished_at=finished_at,
                        duration_ms=duration_ms,
                    )
                    if ticket is not None:
                        record = await ticket.settle(record)
                    await self._write_record(record)
                    if ticket is not None:
                        finalize = getattr(ticket, "finalize", None)
                        if finalize is not None:
                            await finalize(record)
                    return response
            finally:
                if permit is not None:
                    await permit.__aexit__(None, None, None)

            if retry_delay is not None:
                if retry_delay > 0:
                    await self._sleep(retry_delay)
                continue

        raise AssertionError("unreachable: retry loop always returns or raises")

    # ------------------------------------------------------------------ internals
    def _can_retry(self, exc: Exception, attempt_index: int) -> bool:
        if attempt_index >= self._retry_policy.max_retries:
            return False
        return isinstance(exc, ProviderError) and bool(exc.retryable)

    def _failure_record(
        self,
        *,
        context: GatewayContext,
        request: LLMRequest,
        exc: Exception,
        started_at: datetime,
        finished_at: datetime,
        duration_ms: int,
        attempt_no: int = 1,
        stream_emitted: bool = False,
    ) -> LLMCallRecord:
        code = getattr(exc, "code", None)
        error_code = (
            str(code)[:100]
            if isinstance(code, str) and code
            else f"unexpected_{type(exc).__name__.lower()}"[:100]
        )
        message = (str(exc).strip() or type(exc).__name__)[:2000]
        return LLMCallRecord(
            goal_id=context.goal_id,
            task_id=context.task_id,
            run_id=context.run_id,
            purpose=context.purpose,
            status=LLMCallStatus.FAILED,
            provider=self._provider.name,
            model=request.model,
            error_code=error_code,
            error_message=message,
            started_at=started_at,
            finished_at=finished_at,
            duration_ms=duration_ms,
            attempt_no=attempt_no,
            raw_usage={
                "usage_unavailable": True,
                "stream_emitted": stream_emitted,
            },
        )

    async def _write_record(self, record: LLMCallRecord) -> None:
        if self._llm_calls is not None:
            await self._llm_calls.create(record)


def _duration_ms(started_perf: float) -> int:
    return max(0, int((time.perf_counter() - started_perf) * 1000))


__all__ = [
    "GatewayContext",
    "RetryPolicy",
    "ReservationTicket",
    "CallMeter",
    "LLMGateway",
]
