"""Offline tests for the provider abstraction and DeepSeek client."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from ant_nest.config import load_settings
from ant_nest.errors import (
    AuthenticationError,
    ConfigError,
    InsufficientBalanceError,
    OutputParseError,
    PermanentProviderError,
    RateLimitError,
    TransientProviderError,
)
from ant_nest.providers import (
    ChatMessage,
    DeepSeekProvider,
    FinishReason,
    LLMRequest,
    MessageRole,
    ResponseFormat,
    ToolCall,
    ToolDefinition,
    classify_http_status,
    map_finish_reason,
    parse_retry_after,
)

Handler = Callable[[httpx.Request], httpx.Response]
API_KEY = "sk-test-secret-key-1234567890"


def _handler(response_factory: Callable[[httpx.Request], httpx.Response]) -> httpx.MockTransport:
    return httpx.MockTransport(response_factory)


def _provider(handler: Handler) -> DeepSeekProvider:
    return DeepSeekProvider(api_key=API_KEY, transport=_handler(handler))


def _request(**overrides: Any) -> LLMRequest:
    data: dict[str, Any] = {
        "model": "deepseek-flash",
        "messages": [ChatMessage(role=MessageRole.USER, content="你好")],
        "max_tokens": 256,
    }
    data.update(overrides)
    return LLMRequest(**data)


def _success_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": "chatcmpl-test",
        "model": "deepseek-flash",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "好的"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        },
    }
    payload.update(overrides)
    return payload


# ------------------------------------------------------------------ validation & helpers
def test_chat_message_and_request_validation() -> None:
    call = ToolCall(id="call_1", name="word_count", arguments={"text": "hi"})
    assistant = ChatMessage(
        role=MessageRole.ASSISTANT,
        content=None,
        tool_calls=[call],
        reasoning_content="先调用工具",
    )
    tool_message = ChatMessage(
        role=MessageRole.TOOL, content="2", tool_call_id="call_1"
    )
    assert assistant.reasoning_content == "先调用工具"
    assert tool_message.tool_call_id == "call_1"

    with pytest.raises(ValidationError):
        ChatMessage(role=MessageRole.SYSTEM, content="   ")
    with pytest.raises(ValidationError):
        ChatMessage(role=MessageRole.ASSISTANT)
    with pytest.raises(ValidationError):
        ChatMessage(
            role=MessageRole.ASSISTANT,
            tool_calls=[call, ToolCall(id="call_1", name="word_count")],
        )
    with pytest.raises(ValidationError):
        ChatMessage(role=MessageRole.TOOL, content="2")
    with pytest.raises(ValidationError):
        ChatMessage(role=MessageRole.TOOL, content="2", tool_call_id="call_1", tool_calls=[call])
    with pytest.raises(ValidationError):
        ChatMessage(role=MessageRole.USER, content="hi", reasoning_content="x")
    with pytest.raises(ValidationError):
        ChatMessage(role=MessageRole.USER, content="hi", tool_calls=[call])

    tool_schema = {"type": "object", "properties": {"text": {"type": "string"}}}
    tool = ToolDefinition(name="word_count", description="统计词数", parameters=tool_schema)
    assert _request(tools=[tool], tool_choice="auto").tool_choice == "auto"
    assert _request(thinking=True, reasoning_effort="high").reasoning_effort == "high"

    with pytest.raises(ValidationError, match="reasoning_effort"):
        _request(thinking=False, reasoning_effort="high")
    with pytest.raises(ValidationError, match="tool_choice"):
        _request(tool_choice="auto")
    with pytest.raises(ValidationError, match="不能重复"):
        _request(tools=[tool, tool])
    with pytest.raises(ValidationError, match="type 必须为 object"):
        ToolDefinition(
            name="bad_tool",
            description="bad",
            parameters={"type": "array"},
        )
    with pytest.raises(ValidationError):
        _request(model="   ")


@pytest.mark.parametrize(
    ("status_code", "expected_type"),
    [
        (400, PermanentProviderError),
        (401, AuthenticationError),
        (402, InsufficientBalanceError),
        (403, AuthenticationError),
        (408, TransientProviderError),
        (422, PermanentProviderError),
        (429, RateLimitError),
        (500, TransientProviderError),
        (503, TransientProviderError),
        (504, TransientProviderError),
    ],
)
def test_classify_http_status(status_code: int, expected_type: type[Exception]) -> None:
    error = classify_http_status(
        status_code,
        provider="deepseek",
        model="deepseek-flash",
        message="测试错误",
        retry_after_seconds=2.5 if status_code == 429 else None,
    )
    assert type(error) is expected_type
    assert error.status_code == status_code  # type: ignore[attr-defined]
    assert error.provider == "deepseek"  # type: ignore[attr-defined]
    assert "HTTP" in str(error) and "测试错误" in str(error)
    if status_code == 429:
        assert error.retry_after_seconds == 2.5  # type: ignore[attr-defined]
    assert error.retryable is (expected_type in (TransientProviderError, RateLimitError))


def test_parse_retry_after_and_finish_reason_mapping() -> None:
    now = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc)
    assert parse_retry_after("3") == 3.0
    assert parse_retry_after("1.5") == 1.5
    assert parse_retry_after("-5") == 0.0
    assert parse_retry_after("nan") is None
    assert parse_retry_after("soon") is None
    assert parse_retry_after(None) is None
    assert parse_retry_after("   ") is None
    assert parse_retry_after("Sun, 20 Dec 2026 12:00:05 GMT", now=now) == 5.0
    assert parse_retry_after("Sun, 20 Dec 2026 11:59:00 GMT", now=now) == 0.0

    assert map_finish_reason("stop") is FinishReason.STOP
    assert map_finish_reason("tool_calls") is FinishReason.TOOL_CALLS
    assert map_finish_reason("brand_new_reason") is FinishReason.UNKNOWN
    assert map_finish_reason(None) is FinishReason.UNKNOWN


# ------------------------------------------------------------------ constructor / settings
async def test_constructor_and_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ConfigError):
        DeepSeekProvider(api_key="   ")
    with pytest.raises(ConfigError):
        DeepSeekProvider(api_key=API_KEY, base_url="ftp://example.com")
    with pytest.raises(ConfigError):
        DeepSeekProvider(api_key=API_KEY, timeout_seconds=0)
    client = httpx.AsyncClient()
    try:
        with pytest.raises(ValueError, match="不能同时提供"):
            DeepSeekProvider(
                api_key=API_KEY,
                client=client,
                transport=httpx.MockTransport(lambda request: httpx.Response(200)),
            )
    finally:
        await client.aclose()

    monkeypatch.setenv("DEEPSEEK_API_KEY", API_KEY)
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.example.test/v1/")
    settings = load_settings(env_file=None)
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        payload = _success_payload()
        payload["choices"][0]["message"]["content"] = "ok"
        return httpx.Response(200, json=payload)

    provider = DeepSeekProvider.from_settings(settings, transport=_handler(handler))
    assert provider.name == "deepseek"
    assert provider.base_url == "https://api.example.test/v1"
    assert API_KEY not in repr(provider)
    async with provider:
        response = await provider.complete(_request())
    assert response.content == "ok"
    assert captured["url"] == "https://api.example.test/v1/chat/completions"


# ------------------------------------------------------------------ request / response
async def test_complete_basic_request_and_response() -> None:
    captured: dict[str, Any] = {}
    payload = _success_payload(
        id="chatcmpl-basic",
        model="deepseek-v4-pro",
        choices=[
            {
                "index": 0,
                "message": {"role": "assistant", "content": "最终答案"},
                "finish_reason": "stop",
            }
        ],
        usage={
            "prompt_tokens": 120,
            "completion_tokens": 30,
            "total_tokens": 150,
            "prompt_cache_hit_tokens": 40,
            "prompt_cache_miss_tokens": 80,
            "completion_tokens_details": {"reasoning_tokens": 12},
        },
    )

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json=payload)

    request = LLMRequest(
        model="deepseek-v4-pro",
        messages=[
            ChatMessage(role=MessageRole.SYSTEM, content="你是助手"),
            ChatMessage(role=MessageRole.USER, content="你好"),
        ],
        max_tokens=1024,
        temperature=0.2,
        top_p=0.9,
        response_format=ResponseFormat.TEXT,
        thinking=False,
    )
    async with _provider(handler) as provider:
        response = await provider.complete(request)

    assert captured["method"] == "POST"
    assert captured["url"] == "https://api.deepseek.com/chat/completions"
    assert captured["headers"]["authorization"] == f"Bearer {API_KEY}"
    assert captured["headers"]["accept"] == "application/json"
    body = captured["body"]
    assert body["model"] == "deepseek-v4-pro"
    assert body["max_tokens"] == 1024
    assert body["stream"] is False
    assert body["thinking"] == {"type": "disabled"}
    assert body["response_format"] == {"type": "text"}
    assert body["temperature"] == 0.2
    assert body["top_p"] == 0.9
    assert "reasoning_effort" not in body
    assert "tools" not in body
    assert body["messages"] == [
        {"role": "system", "content": "你是助手"},
        {"role": "user", "content": "你好"},
    ]

    assert response.provider == "deepseek"
    assert response.model == "deepseek-v4-pro"
    assert response.content == "最终答案"
    assert response.reasoning_content is None
    assert response.tool_calls == []
    assert response.finish_reason is FinishReason.STOP
    assert response.request_id == "chatcmpl-basic"
    assert response.usage.input_tokens == 120
    assert response.usage.cached_input_tokens == 40
    assert response.usage.output_tokens == 30
    assert response.usage.reasoning_tokens == 12
    assert response.usage.total_tokens == 150
    assert response.raw_usage is not None and response.raw_usage["prompt_tokens"] == 120
    assert response.latency_ms >= 0


async def test_complete_thinking_json_and_tool_history() -> None:
    captured: dict[str, Any] = {}
    schema = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    }
    payload = _success_payload(
        id="chatcmpl-tool",
        model="deepseek-v4-pro",
        choices=[
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_abc",
                            "type": "function",
                            "function": {
                                "name": "word_count",
                                "arguments": '{"text": "hello world"}',
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        usage={"prompt_tokens": 200, "completion_tokens": 50, "prompt_cache_hit_tokens": 50},
    )

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json=payload)

    call = ToolCall(id="call_prev", name="word_count", arguments={"text": "hi"})
    request = LLMRequest(
        model="deepseek-v4-pro",
        messages=[
            ChatMessage(role=MessageRole.SYSTEM, content="json only"),
            ChatMessage(role=MessageRole.USER, content="统计字数"),
            ChatMessage(
                role=MessageRole.ASSISTANT,
                content=None,
                tool_calls=[call],
                reasoning_content="需要先调用工具",
            ),
            ChatMessage(role=MessageRole.TOOL, content="2", tool_call_id="call_prev"),
        ],
        max_tokens=2048,
        temperature=0.7,
        top_p=0.8,
        response_format=ResponseFormat.JSON_OBJECT,
        thinking=True,
        reasoning_effort="max",
        tools=[
            ToolDefinition(name="word_count", description="统计词数", parameters=schema),
            ToolDefinition(name="char_count", description="统计字符数", parameters=schema),
        ],
        tool_choice="auto",
    )
    async with _provider(handler) as provider:
        response = await provider.complete(request)

    body = captured["body"]
    assert body["thinking"] == {"type": "enabled"}
    assert body["reasoning_effort"] == "max"
    assert body["response_format"] == {"type": "json_object"}
    assert "temperature" not in body and "top_p" not in body
    assert body["tool_choice"] == "auto"
    assert [tool["function"]["name"] for tool in body["tools"]] == ["word_count", "char_count"]
    assert body["tools"][0]["type"] == "function"
    assert body["tools"][0]["function"]["parameters"] == schema
    assistant_json = body["messages"][2]
    assert assistant_json["role"] == "assistant"
    assert assistant_json["content"] is None
    assert assistant_json["reasoning_content"] == "需要先调用工具"
    assert assistant_json["tool_calls"][0]["id"] == "call_prev"
    assert assistant_json["tool_calls"][0]["type"] == "function"
    assert json.loads(assistant_json["tool_calls"][0]["function"]["arguments"]) == {"text": "hi"}
    assert body["messages"][3] == {
        "role": "tool",
        "tool_call_id": "call_prev",
        "content": "2",
    }

    assert response.content == ""
    assert response.finish_reason is FinishReason.TOOL_CALLS
    assert response.model == "deepseek-v4-pro"
    assert response.tool_calls == [
        ToolCall(id="call_abc", name="word_count", arguments={"text": "hello world"})
    ]
    assert response.usage.cached_input_tokens == 50
    assert response.usage.total_tokens == 250


async def test_usage_fallbacks_blank_content_and_unknown_finish_reason() -> None:
    payload = {
        "id": "chatcmpl-fallback",
        "model": "deepseek-flash",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "   "},
                "finish_reason": "brand_new_reason",
            }
        ],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "prompt_tokens_details": {"cached_tokens": 30},
            "completion_tokens_details": {"reasoning_tokens": 5},
        },
    }
    async with _provider(lambda request: httpx.Response(200, json=payload)) as provider:
        response = await provider.complete(_request())
    assert response.content == "   "
    assert response.finish_reason is FinishReason.UNKNOWN
    assert response.usage.cached_input_tokens == 30
    assert response.usage.reasoning_tokens == 5
    assert response.usage.total_tokens == 120

    payload_without_usage = {
        "choices": [
            {
                "message": {"role": "assistant", "content": None},
                "finish_reason": "length",
            }
        ]
    }
    async with _provider(
        lambda request: httpx.Response(200, json=payload_without_usage)
    ) as provider:
        second = await provider.complete(_request(model="deepseek-v4-pro"))
    assert second.content == ""
    assert second.model == "deepseek-v4-pro"
    assert second.finish_reason is FinishReason.LENGTH
    assert second.usage.total_tokens == 0
    assert second.raw_usage is None
    assert second.request_id is None


# ------------------------------------------------------------------ error handling
@pytest.mark.parametrize(
    ("status_code", "headers", "expected_type", "expected_retry_after"),
    [
        (400, {}, PermanentProviderError, None),
        (401, {}, AuthenticationError, None),
        (402, {}, InsufficientBalanceError, None),
        (403, {}, AuthenticationError, None),
        (422, {}, PermanentProviderError, None),
        (429, {"Retry-After": "3"}, RateLimitError, 3.0),
        (500, {}, TransientProviderError, None),
        (503, {}, TransientProviderError, None),
        (504, {}, TransientProviderError, None),
    ],
)
async def test_http_errors_map_to_domain_errors(
    status_code: int,
    headers: dict[str, str],
    expected_type: type[Exception],
    expected_retry_after: float | None,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code,
            headers=headers,
            json={
                "error": {
                    "message": "测试错误信息",
                    "type": "invalid_request_error",
                    "code": "test_error_code",
                }
            },
        )

    with pytest.raises(expected_type) as excinfo:
        async with _provider(handler) as provider:
            await provider.complete(_request(model="deepseek-v4-pro"))
    error = excinfo.value
    assert error.provider == "deepseek"  # type: ignore[attr-defined]
    assert error.model == "deepseek-v4-pro"  # type: ignore[attr-defined]
    assert error.status_code == status_code  # type: ignore[attr-defined]
    assert "测试错误信息" in str(error)
    assert error.details.get("error_code") == "test_error_code"  # type: ignore[attr-defined]
    if expected_retry_after is not None:
        assert error.retry_after_seconds == expected_retry_after  # type: ignore[attr-defined]


async def test_non_json_error_body_is_preserved() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="upstream gateway down")

    with pytest.raises(TransientProviderError, match="upstream gateway down"):
        async with _provider(handler) as provider:
            await provider.complete(_request())


async def test_timeout_and_transport_errors_are_transient() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("read timeout", request=request)

    with pytest.raises(TransientProviderError, match="超时") as excinfo:
        async with _provider(timeout_handler) as provider:
            await provider.complete(_request())
    assert excinfo.value.retryable is True
    assert excinfo.value.details.get("error_type") == "ReadTimeout"

    def connect_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(TransientProviderError, match="网络传输失败") as excinfo:
        async with _provider(connect_handler) as provider:
            await provider.complete(_request())
    assert excinfo.value.details.get("error_type") == "ConnectError"


@pytest.mark.parametrize(
    ("response_kwargs", "message_part"),
    [
        ({"text": "not-json"}, "无法解析"),
        ({"json": {"choices": []}}, "缺少 choices"),
        ({"json": {"choices": [{"message": {"content": 123}, "finish_reason": "stop"}]}}, "content"),
        (
            {
                "json": {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_bad",
                                        "function": {"name": "word_count", "arguments": "{oops"},
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                }
            },
            "arguments",
        ),
        (
            {
                "json": {
                    "choices": [{"message": {"role": "assistant", "content": "x"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 1, "prompt_cache_hit_tokens": 11},
                }
            },
            "prompt_cache_hit_tokens",
        ),
    ],
)
async def test_malformed_success_responses_raise_output_parse_error(
    response_kwargs: dict[str, Any], message_part: str
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, **response_kwargs)

    with pytest.raises(OutputParseError, match=message_part):
        async with _provider(handler) as provider:
            await provider.complete(_request())


async def test_complete_stream_emits_sse_deltas_and_usage() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        chunks = [
            {"id": "chatcmpl-stream", "model": "deepseek-flash",
             "choices": [{"delta": {"content": "你"}, "finish_reason": None}]},
            {"id": "chatcmpl-stream", "model": "deepseek-flash",
             "choices": [{"delta": {"content": "好"}, "finish_reason": None}]},
            {"id": "chatcmpl-stream", "model": "deepseek-flash",
             "choices": [{"delta": {}, "finish_reason": "stop"}]},
            {"id": "chatcmpl-stream", "model": "deepseek-flash", "choices": [],
             "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}},
        ]
        body = "".join(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n" for chunk in chunks)
        body += "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode("utf-8"))

    async with _provider(handler) as provider:
        deltas: list[str] = []

        async def on_delta(text: str) -> None:
            deltas.append(text)

        response = await provider.complete_stream(_request(max_tokens=16), on_delta)

    assert captured["body"]["stream"] is True
    assert captured["body"]["stream_options"] == {"include_usage": True}
    assert deltas == ["你", "好"]
    assert response.content == "你好"
    assert response.finish_reason is FinishReason.STOP
    assert response.request_id == "chatcmpl-stream"
    assert response.usage.input_tokens == 10
    assert response.usage.output_tokens == 2
