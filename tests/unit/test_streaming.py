"""Tests for live progress rendering and gateway streaming callbacks."""

from __future__ import annotations

from io import StringIO

import pytest

from ant_nest.cli import _ProgressPrinter
from ant_nest.core.progress import LiveStatus, ProgressEvent
from ant_nest.errors import TransientProviderError
from ant_nest.providers.base import (
    ChatMessage,
    FinishReason,
    LLMRequest,
    LLMResponse,
    MessageRole,
    TokenUsage,
)
from ant_nest.providers.gateway import GatewayContext, LLMGateway, RetryPolicy
from ant_nest.schemas import LLMPurpose


async def test_progress_printer_marks_partial_and_streams_final_only() -> None:
    out, err = StringIO(), StringIO()
    printer = _ProgressPrinter(out=out, err=err)
    await printer(ProgressEvent(kind="status", status=LiveStatus.PLANNING, text="蚁后正在规划"))
    await printer(ProgressEvent(
        kind="partial", status=LiveStatus.PARTIAL, title="任务一",
        text="阶段性正文", is_final=False,
    ))
    await printer(ProgressEvent(kind="delta", status=LiveStatus.RUNNING, text="最终"))
    await printer(ProgressEvent(kind="delta", status=LiveStatus.RUNNING, text="答案"))
    await printer(ProgressEvent(kind="status", status=LiveStatus.COMPLETED, text="完成"))
    printer.finish()

    assert "[PLANNING] 蚁后正在规划" in err.getvalue()
    assert "[COMPLETED] 完成" in err.getvalue()
    assert "[阶段性成果] 任务一（已通过验收，非最终答案）" in out.getvalue()
    assert "最终答案（流式生成中）" in out.getvalue()
    assert out.getvalue().rfind("最终答案") > out.getvalue().find("阶段性成果")
    assert out.getvalue().endswith("最终答案\n")


def _request() -> LLMRequest:
    return LLMRequest(
        model="stream-model",
        messages=[ChatMessage(role=MessageRole.USER, content="hi")],
        max_tokens=16,
    )


def _context() -> GatewayContext:
    return GatewayContext(goal_id="g_stream_test", purpose=LLMPurpose.QUEEN_SYNTHESIZE)


class _StreamingProvider:
    name = "ollama"

    def __init__(self) -> None:
        self.calls = 0
        self.stream_calls = 0

    async def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        raise AssertionError("streaming gateway should use complete_stream")

    async def complete_stream(self, request: LLMRequest, on_delta) -> LLMResponse:
        self.stream_calls += 1
        await on_delta("最终")
        await on_delta("答案")
        return LLMResponse(
            provider=self.name,
            model=request.model,
            content="最终答案",
            finish_reason=FinishReason.STOP,
            usage=TokenUsage(input_tokens=10, output_tokens=4),
            latency_ms=1,
        )

    async def aclose(self) -> None:
        return None


async def test_gateway_uses_complete_stream_when_delta_callback_is_given() -> None:
    provider = _StreamingProvider()
    gateway = LLMGateway(provider)  # type: ignore[arg-type]
    deltas: list[str] = []

    async def on_delta(text: str) -> None:
        deltas.append(text)

    response = await gateway.complete(_request(), context=_context(), on_delta=on_delta)
    assert response.content == "最终答案"
    assert provider.calls == 0
    assert provider.stream_calls == 1
    assert deltas == ["最终", "答案"]


async def test_gateway_non_stream_keeps_existing_provider_interface() -> None:
    class _LegacyProvider:
        name = "deepseek"

        def __init__(self) -> None:
            self.calls = 0

        async def complete(self, request: LLMRequest) -> LLMResponse:
            self.calls += 1
            return LLMResponse(
                provider=self.name, model=request.model, content="完整答案",
                finish_reason=FinishReason.STOP, usage=TokenUsage(), latency_ms=1,
            )

        async def aclose(self) -> None:
            return None

    provider = _LegacyProvider()
    gateway = LLMGateway(provider)  # type: ignore[arg-type]
    response = await gateway.complete(_request(), context=_context())
    assert response.content == "完整答案"
    assert provider.calls == 1


async def test_gateway_does_not_retry_after_partial_stream_was_emitted() -> None:
    class _FlakyStreamProvider:
        name = "ollama"

        def __init__(self) -> None:
            self.stream_calls = 0

        async def complete(self, request: LLMRequest) -> LLMResponse:
            raise AssertionError("should not use non-stream complete")

        async def complete_stream(self, request: LLMRequest, on_delta) -> LLMResponse:
            self.stream_calls += 1
            await on_delta("部分")
            raise TransientProviderError("流式中断", provider=self.name, model=request.model)

        async def aclose(self) -> None:
            return None

    provider = _FlakyStreamProvider()
    gateway = LLMGateway(
        provider,  # type: ignore[arg-type]
        retry_policy=RetryPolicy(max_retries=2),
    )
    deltas: list[str] = []

    async def on_delta(text: str) -> None:
        deltas.append(text)

    with pytest.raises(TransientProviderError, match="流式中断"):
        await gateway.complete(_request(), context=_context(), on_delta=on_delta)
    assert provider.stream_calls == 1
    assert deltas == ["部分"]
