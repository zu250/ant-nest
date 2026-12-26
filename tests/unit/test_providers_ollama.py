"""Offline tests for OllamaProvider and the LLMRequest JSON-schema extension."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from ant_nest.config import load_settings
from ant_nest.errors import (
    ConfigError,
    OutputParseError,
    PermanentProviderError,
    RateLimitError,
    TransientProviderError,
)
from ant_nest.providers import (
    ChatMessage,
    FinishReason,
    LLMRequest,
    MessageRole,
    OllamaProvider,
    ResponseFormat,
    ToolCall,
    ToolDefinition,
)

BASE_URL = "http://127.0.0.1:11434"
Handler = Callable[[httpx.Request], httpx.Response]
JSON_SCHEMA = {
    "type": "object",
    "properties": {"summary": {"type": "string"}},
    "required": ["summary"],
    "additionalProperties": False,
}


def _provider(handler: Handler, **kwargs: Any) -> OllamaProvider:
    kwargs.setdefault("num_ctx", 4096)
    return OllamaProvider(
        base_url=BASE_URL, transport=httpx.MockTransport(handler), **kwargs
    )


def _request(**overrides: Any) -> LLMRequest:
    data: dict[str, Any] = {
        "model": "qwen3:4b",
        "messages": [ChatMessage(role=MessageRole.USER, content="你好")],
        "max_tokens": 256,
    }
    data.update(overrides)
    return LLMRequest(**data)


def _success_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": "qwen3:4b",
        "created_at": "2026-12-20T09:00:00Z",
        "message": {"role": "assistant", "content": "你好"},
        "done": True,
        "done_reason": "stop",
        "total_duration": 123456789,
        "load_duration": 1000,
        "prompt_eval_count": 20,
        "prompt_eval_cached_count": 5,
        "eval_count": 8,
        "prompt_eval_duration": 1000,
        "eval_duration": 2000,
    }
    payload.update(overrides)
    return payload


# ------------------------------------------------------------------ base extension
def test_request_json_schema_validation() -> None:
    valid = _request(
        response_format=ResponseFormat.JSON_OBJECT, json_schema=JSON_SCHEMA
    )
    assert valid.json_schema == JSON_SCHEMA
    assert _request(response_format=ResponseFormat.JSON_OBJECT).json_schema is None

    with pytest.raises(ValidationError, match="json_schema"):
        _request(response_format=ResponseFormat.TEXT, json_schema=JSON_SCHEMA)
    with pytest.raises(ValidationError, match="type 必须为 object"):
        _request(
            response_format=ResponseFormat.JSON_OBJECT,
            json_schema={"type": "array"},
        )
    with pytest.raises(ValidationError, match="JSON"):
        _request(
            response_format=ResponseFormat.JSON_OBJECT,
            json_schema={"type": "object", "default": {1, 2}},
        )
    with pytest.raises(ValidationError, match="50000"):
        _request(
            response_format=ResponseFormat.JSON_OBJECT,
            json_schema={"type": "object", "description": "x" * 50_001},
        )


# ------------------------------------------------------------------ constructor / settings
async def test_constructor_and_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ConfigError):
        OllamaProvider(base_url="ftp://example.com")
    with pytest.raises(ConfigError):
        OllamaProvider(base_url=BASE_URL, timeout_seconds=0)
    with pytest.raises(ConfigError):
        OllamaProvider(base_url=BASE_URL, num_ctx=0)
    client = httpx.AsyncClient()
    try:
        with pytest.raises(ValueError, match="不能同时提供"):
            OllamaProvider(
                base_url=BASE_URL,
                client=client,
                transport=httpx.MockTransport(lambda request: httpx.Response(200)),
            )
    finally:
        await client.aclose()

    monkeypatch.setenv("ANT_OLLAMA_BASE_URL", "http://127.0.0.1:11434/api/")
    monkeypatch.setenv("ANT_OLLAMA_NUM_CTX", "2048")
    monkeypatch.setenv("ANT_OLLAMA_KEEP_ALIVE", "12m")
    monkeypatch.setenv("ANT_LLM_TIMEOUT_SECONDS", "30")
    monkeypatch.setenv("ANT_LLM_CONNECT_TIMEOUT_SECONDS", "2")
    settings = load_settings(env_file=None)
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json=_success_payload())

    provider = OllamaProvider.from_settings(settings, transport=httpx.MockTransport(handler))
    assert provider.name == "ollama"
    assert provider.base_url == BASE_URL
    async with provider:
        response = await provider.complete(_request())
    assert response.content == "你好"
    assert captured["url"] == f"{BASE_URL}/api/chat"
    assert captured["body"]["options"]["num_ctx"] == 2048
    assert captured["body"]["keep_alive"] == "12m"


# ------------------------------------------------------------------ request / response
async def test_complete_basic_request_and_response() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json=_success_payload())

    request = _request(max_tokens=512, temperature=0.3, top_p=0.8)
    async with _provider(handler) as provider:
        response = await provider.complete(request)

    assert captured["method"] == "POST"
    assert captured["url"] == f"{BASE_URL}/api/chat"
    assert captured["headers"]["accept"] == "application/json"
    assert captured["headers"]["content-type"].startswith("application/json")
    body = captured["body"]
    assert body["model"] == "qwen3:4b"
    assert body["stream"] is False
    assert body["think"] is False
    assert body["options"] == {
        "num_predict": 512,
        "num_ctx": 4096,
        "temperature": 0.3,
        "top_p": 0.8,
    }
    assert "format" not in body
    assert "tools" not in body
    assert body["messages"] == [{"role": "user", "content": "你好"}]

    assert response.provider == "ollama"
    assert response.model == "qwen3:4b"
    assert response.content == "你好"
    assert response.reasoning_content is None
    assert response.tool_calls == []
    assert response.finish_reason is FinishReason.STOP
    assert response.request_id is None
    assert response.usage.input_tokens == 20
    assert response.usage.cached_input_tokens == 5
    assert response.usage.output_tokens == 8
    assert response.usage.reasoning_tokens == 0
    assert response.usage.total_tokens == 28
    assert response.raw_usage is not None
    assert response.raw_usage["prompt_eval_count"] == 20
    assert response.raw_usage["total_duration"] == 123456789
    assert response.latency_ms >= 0


async def test_thinking_json_schema_and_tool_history() -> None:
    captured: dict[str, Any] = {}
    payload = {
        "model": "qwen3:4b",
        "message": {
            "role": "assistant",
            "content": "",
            "thinking": "需要调用工具",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": "word_count", "arguments": {"text": "hello"}},
                }
            ],
        },
        "done": True,
        "done_reason": "tool_calls",
        "prompt_eval_count": 50,
        "eval_count": 10,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json=payload)

    schema = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    }
    request = LLMRequest(
        model="qwen3:4b",
        messages=[
            ChatMessage(role=MessageRole.SYSTEM, content="只输出 json"),
            ChatMessage(role=MessageRole.USER, content="统计字数"),
            ChatMessage(
                role=MessageRole.ASSISTANT,
                content=None,
                tool_calls=[ToolCall(id="call_prev", name="word_count", arguments={"text": "hi"})],
                reasoning_content="先思考一下",
            ),
            ChatMessage(role=MessageRole.TOOL, content="2", tool_call_id="call_prev"),
        ],
        max_tokens=1024,
        response_format=ResponseFormat.JSON_OBJECT,
        json_schema=JSON_SCHEMA,
        thinking=True,
        reasoning_effort="high",
        tools=[ToolDefinition(name="word_count", description="统计词数", parameters=schema)],
        tool_choice="auto",
    )
    async with _provider(handler) as provider:
        response = await provider.complete(request)

    body = captured["body"]
    assert body["think"] is True
    assert body["format"] == JSON_SCHEMA
    assert body["options"]["num_predict"] == 1024
    assert body["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "word_count",
                "description": "统计词数",
                "parameters": schema,
            },
        }
    ]
    assert body["messages"][0] == {"role": "system", "content": "只输出 json"}
    assert body["messages"][1] == {"role": "user", "content": "统计字数"}
    assert body["messages"][2] == {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "type": "function",
                "function": {"name": "word_count", "arguments": {"text": "hi"}},
            }
        ],
        "thinking": "先思考一下",
    }
    assert body["messages"][3] == {
        "role": "tool",
        "tool_name": "word_count",
        "content": "2",
    }

    assert response.content == ""
    assert response.reasoning_content == "需要调用工具"
    assert response.finish_reason is FinishReason.TOOL_CALLS
    assert response.tool_calls == [
        ToolCall(id="ollama_call_0", name="word_count", arguments={"text": "hello"})
    ]
    assert response.usage.input_tokens == 50
    assert response.usage.cached_input_tokens == 0
    assert response.usage.output_tokens == 10


async def test_json_mode_without_schema_tool_choice_none_and_keep_alive() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json=_success_payload())

    tool = ToolDefinition(
        name="word_count",
        description="统计词数",
        parameters={"type": "object", "properties": {"text": {"type": "string"}}},
    )
    request = _request(
        response_format=ResponseFormat.JSON_OBJECT,
        tools=[tool],
        tool_choice="none",
    )
    async with _provider(handler, keep_alive="5m") as provider:
        await provider.complete(request)

    body = captured["body"]
    assert body["format"] == "json"
    assert "tools" not in body
    assert body["keep_alive"] == "5m"


async def test_response_fallbacks_and_string_tool_arguments() -> None:
    payload = {
        "message": {
            "content": None,
            "tool_calls": [
                {
                    "function": {
                        "name": "word_count",
                        "arguments": '{"text": "from string"}',
                    }
                }
            ],
        },
        "eval_count": 3,
    }
    async with _provider(lambda request: httpx.Response(200, json=payload)) as provider:
        response = await provider.complete(_request(model="qwen3:8b"))

    assert response.content == ""
    assert response.reasoning_content is None
    assert response.model == "qwen3:8b"
    assert response.finish_reason is FinishReason.UNKNOWN
    assert response.tool_calls == [
        ToolCall(id="ollama_call_0", name="word_count", arguments={"text": "from string"})
    ]
    assert response.usage.input_tokens == 0
    assert response.usage.output_tokens == 3
    assert response.usage.total_tokens == 3
    assert response.raw_usage == {"eval_count": 3}


async def test_unmatched_tool_message_is_rejected_before_http() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_success_payload())

    request = _request(
        messages=[
            ChatMessage(role=MessageRole.USER, content="你好"),
            ChatMessage(role=MessageRole.TOOL, content="结果", tool_call_id="call_missing"),
        ]
    )
    with pytest.raises(ValueError, match="tool_call_id"):
        async with _provider(handler) as provider:
            await provider.complete(request)
    assert calls == 0


# ------------------------------------------------------------------ errors
@pytest.mark.parametrize(
    ("status_code", "headers", "expected_type", "expected_retry_after"),
    [
        (400, {}, PermanentProviderError, None),
        (404, {}, PermanentProviderError, None),
        (429, {"Retry-After": "2"}, RateLimitError, 2.0),
        (500, {}, TransientProviderError, None),
        (503, {}, TransientProviderError, None),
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
            json={"error": "model 'qwen3:4b' not found"},
        )

    with pytest.raises(expected_type) as excinfo:
        async with _provider(handler) as provider:
            await provider.complete(_request())
    error = excinfo.value
    assert error.provider == "ollama"  # type: ignore[attr-defined]
    assert error.model == "qwen3:4b"  # type: ignore[attr-defined]
    assert error.status_code == status_code  # type: ignore[attr-defined]
    assert "model 'qwen3:4b' not found" in str(error)
    if expected_retry_after is not None:
        assert error.retry_after_seconds == expected_retry_after  # type: ignore[attr-defined]


async def test_non_json_error_body_is_preserved() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="ollama gateway down")

    with pytest.raises(TransientProviderError, match="ollama gateway down"):
        async with _provider(handler) as provider:
            await provider.complete(_request())


async def test_timeout_and_connection_errors_are_transient() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(TransientProviderError, match="超时") as excinfo:
        async with _provider(timeout_handler) as provider:
            await provider.complete(_request())
    assert excinfo.value.retryable is True
    assert excinfo.value.details.get("error_type") == "ReadTimeout"

    def connect_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(TransientProviderError, match="无法连接 Ollama 服务") as excinfo:
        async with _provider(connect_handler) as provider:
            await provider.complete(_request())
    assert excinfo.value.details.get("error_type") == "ConnectError"


@pytest.mark.parametrize(
    ("response_kwargs", "message_part"),
    [
        ({"text": "not-json"}, "无法解析"),
        ({"json": {"done": True}}, "缺少 message"),
        ({"json": {"message": {"role": "user", "content": "x"}}}, "assistant"),
        ({"json": {"message": {"role": "assistant", "content": 123}}}, "content"),
        (
            {
                "json": {
                    "message": {"role": "assistant", "content": "x"},
                    "prompt_eval_count": 6,
                    "prompt_eval_cached_count": 7,
                }
            },
            "prompt_eval_cached_count",
        ),
        (
            {
                "json": {
                    "message": {"role": "assistant", "content": "x"},
                    "eval_count": -1,
                }
            },
            "eval_count",
        ),
        (
            {
                "json": {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"function": {"name": "word_count", "arguments": "{bad"}}
                        ],
                    }
                }
            },
            "arguments",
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


# ------------------------------------------------------------------ /api/tags
async def test_list_models_and_has_model() -> None:
    models_payload = {
        "models": [
            {
                "name": "qwen3:4b",
                "model": "qwen3:4b",
                "size": 123456789,
                "digest": "sha256:abc",
                "modified_at": "2026-12-01T10:00:00Z",
                "details": {"format": "gguf", "parameter_size": "4B"},
            },
            {"name": "llama3:latest", "model": "llama3:latest", "size": 456},
        ]
    }
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, str(request.url)))
        return httpx.Response(200, json=models_payload)

    async with _provider(handler) as provider:
        models = await provider.list_models()
        assert [model.name for model in models] == ["qwen3:4b", "llama3:latest"]
        assert models[0].size == 123456789
        assert models[0].details == {"format": "gguf", "parameter_size": "4B"}
        assert await provider.has_model("qwen3:4b") is True
        assert await provider.has_model("qwen3:latest") is False
        # "model" without tag is treated as "model:latest" for matching.
        assert await provider.has_model("llama3") is True
        assert await provider.has_model("missing:1b") is False

    assert seen
    assert all(method == "GET" and url == f"{BASE_URL}/api/tags" for method, url in seen)


async def test_list_models_errors() -> None:
    def malformed(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"models": "bad"})

    with pytest.raises(OutputParseError, match="models"):
        async with _provider(malformed) as provider:
            await provider.list_models()

    def server_error(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "ollama exploded"})

    with pytest.raises(TransientProviderError, match="ollama exploded"):
        async with _provider(server_error) as provider:
            await provider.list_models()

    def connect_error(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(TransientProviderError, match="无法连接 Ollama 服务"):
        async with _provider(connect_error) as provider:
            await provider.list_models()


async def test_preload_uses_empty_generate_request_and_updates_keep_alive() -> None:
    captured: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        captured.append((str(request.url), body))
        if str(request.url).endswith("/api/generate"):
            return httpx.Response(
                200,
                json={"model": "qwen3:4b", "response": "", "done": True, "done_reason": "load"},
            )
        return httpx.Response(200, json=_success_payload())

    async with _provider(handler, keep_alive="30m") as provider:
        await provider.preload("qwen3:4b", keep_alive="15m", timeout_seconds=12)
        provider.set_keep_alive("2m")
        await provider.complete(_request())

    url, preload_body = captured[0]
    assert url == f"{BASE_URL}/api/generate"
    assert preload_body == {
        "model": "qwen3:4b",
        "stream": False,
        "keep_alive": "15m",
        "options": {"num_ctx": 4096},
    }
    assert "messages" not in preload_body
    assert captured[1][1]["keep_alive"] == "2m"


async def test_complete_stream_emits_ndjson_deltas_and_metrics() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        lines = [
            {"model": "qwen3:4b", "message": {"role": "assistant", "content": "你"}, "done": False},
            {"model": "qwen3:4b", "message": {"role": "assistant", "content": "好"}, "done": False},
            {"model": "qwen3:4b", "message": {"role": "assistant", "content": ""}, "done": True,
             "done_reason": "stop", "prompt_eval_count": 10, "eval_count": 2},
        ]
        body = "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines)
        return httpx.Response(200, headers={"content-type": "application/x-ndjson"}, content=body.encode("utf-8"))

    async with _provider(handler) as provider:
        deltas: list[str] = []

        async def on_delta(text: str) -> None:
            deltas.append(text)

        response = await provider.complete_stream(_request(max_tokens=16), on_delta)

    assert captured["body"]["stream"] is True
    assert deltas == ["你", "好"]
    assert response.content == "你好"
    assert response.finish_reason is FinishReason.STOP
    assert response.usage.input_tokens == 10
    assert response.usage.output_tokens == 2
