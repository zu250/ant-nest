"""Tests for per-provider/per-model gateways and gateway integration."""

from __future__ import annotations

import asyncio

import pytest

from ant_nest.errors import ModelQueueTimeoutError
from ant_nest.providers.base import (
    ChatMessage,
    FinishReason,
    LLMRequest,
    LLMResponse,
    MessageRole,
    TokenUsage,
)
from ant_nest.providers.gateway import GatewayContext, LLMGateway
from ant_nest.providers.queues import ModelRequestGate
from ant_nest.schemas import LLMPurpose


def _request(model: str = "m1") -> LLMRequest:
    return LLMRequest(
        model=model,
        messages=[ChatMessage(role=MessageRole.USER, content="hi")],
        max_tokens=16,
    )


def _context() -> GatewayContext:
    return GatewayContext(goal_id="g_queue_test", purpose=LLMPurpose.WORKER_EXECUTE)


class _Provider:
    name = "ollama"

    def __init__(self) -> None:
        self.active = 0
        self.max_active = 0
        self.calls = 0
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.entered.set()
        await self.release.wait()
        self.active -= 1
        return LLMResponse(
            provider=self.name,
            model=request.model,
            content="ok",
            finish_reason=FinishReason.STOP,
            usage=TokenUsage(input_tokens=1, output_tokens=1),
            latency_ms=1,
        )

    async def aclose(self) -> None:
        return None


async def test_model_gate_is_limited_and_independent_per_model() -> None:
    gate = ModelRequestGate(cloud_limit=2, local_limit=1, other_limit=2)

    async with gate.permit(provider="ollama", model="m1"):
        assert gate.active("ollama", "m1") == 1
        assert gate.limit_for("ollama", "m1") == 1
        # A different model of the same provider has its own semaphore.
        async with gate.permit(provider="ollama", model="m2"):
            assert gate.active("ollama", "m2") == 1
        async with gate.permit(provider="deepseek", model="deepseek-v4-pro"):
            assert gate.limit_for("deepseek", "deepseek-v4-pro") == 2

    assert gate.active("ollama", "m1") == 0
    assert gate.waiting("ollama", "m1") == 0


async def test_gateway_waits_for_same_model_slot_then_releases() -> None:
    gate = ModelRequestGate(local_limit=1)
    provider = _Provider()
    gateway = LLMGateway(provider, request_gate=gate)
    first = asyncio.create_task(gateway.complete(_request(), context=_context()))
    await asyncio.wait_for(provider.entered.wait(), timeout=1.0)

    second = asyncio.create_task(gateway.complete(_request(), context=_context()))
    # Yield once so the second call reaches the gate.
    await asyncio.sleep(0)
    assert gate.waiting("ollama", "m1") == 1
    assert provider.max_active == 1

    provider.release.set()
    first_response, second_response = await asyncio.wait_for(
        asyncio.gather(first, second), timeout=2.0
    )
    assert first_response.content == second_response.content == "ok"
    assert provider.calls == 2
    assert provider.max_active == 1
    assert gate.active("ollama", "m1") == 0
    assert gate.waiting("ollama", "m1") == 0


async def test_gateway_releases_slot_when_provider_fails() -> None:
    class _FailingProvider(_Provider):
        async def complete(self, request: LLMRequest) -> LLMResponse:
            raise RuntimeError("boom")

    gate = ModelRequestGate(local_limit=1)
    gateway = LLMGateway(_FailingProvider(), request_gate=gate)
    with pytest.raises(RuntimeError, match="boom"):
        await gateway.complete(_request(), context=_context())
    assert gate.active("ollama", "m1") == 0
    assert gate.waiting("ollama", "m1") == 0


async def test_model_gate_times_out_waiting_without_leaking_counters() -> None:
    gate = ModelRequestGate(local_limit=1, wait_timeout_seconds=0.02)
    async with gate.permit(provider="ollama", model="m1"):
        with pytest.raises(ModelQueueTimeoutError, match="队列等待超过"):
            async with gate.permit(provider="ollama", model="m1"):
                pass
        assert gate.waiting("ollama", "m1") == 0
        assert gate.active("ollama", "m1") == 1
    assert gate.active("ollama", "m1") == 0


async def test_cancelled_gateway_request_releases_model_slot() -> None:
    gate = ModelRequestGate(local_limit=1)
    provider = _Provider()
    gateway = LLMGateway(provider, request_gate=gate)
    task = asyncio.create_task(gateway.complete(_request(), context=_context()))
    await asyncio.wait_for(provider.entered.wait(), timeout=1.0)
    assert gate.active("ollama", "m1") == 1

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert gate.active("ollama", "m1") == 0
    assert gate.waiting("ollama", "m1") == 0
