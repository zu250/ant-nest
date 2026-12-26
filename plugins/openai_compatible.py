"""Example provider plugin for OpenAI-compatible Chat Completions endpoints.

Enable with (for example):

    ANT_ENABLED_PLUGINS=["openai_compatible"]
    ANT_QUEEN_PROVIDER=openai_compat
    ANT_CLOUD_WORKER_PROVIDER=openai_compat
    ANT_QUEEN_MODEL=<model served by your endpoint>
    ANT_CLOUD_WORKER_MODEL=<model served by your endpoint>
    ANT_VERIFIER_MODEL=<model served by your endpoint>
    ANT_PLUGIN_OPENAI_BASE_URL=http://127.0.0.1:1234/v1
    ANT_PLUGIN_OPENAI_API_KEY=...      # optional for local servers

Model names still come from the normal ANT_* settings and must have prices in
config/pricing.json. DeepSeek-specific thinking parameters and ``json_schema``
are not sent; ``json_object`` response_format and OpenAI-style tools are.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any
from urllib.parse import urlsplit

import httpx
from pydantic import ValidationError

from ant_nest.errors import (
    ConfigError,
    OutputParseError,
    ProviderError,
    TransientProviderError,
)
from ant_nest.plugins import PluginAPI
from ant_nest.providers.base import (
    ChatMessage,
    ChatProvider,
    LLMRequest,
    LLMResponse,
    MessageRole,
    ResponseFormat,
    ToolCall,
    classify_http_status,
    map_finish_reason,
    parse_retry_after,
)
from ant_nest.schemas import PluginCapability, PluginManifest, TokenUsage

PROVIDER_NAME = "openai_compat"
BASE_URL_ENV = "ANT_PLUGIN_OPENAI_BASE_URL"
API_KEY_ENV = "ANT_PLUGIN_OPENAI_API_KEY"

manifest = PluginManifest(
    id="openai_compatible",
    name="OpenAI-Compatible Provider",
    version="1.0.0",
    description="通用 OpenAI 兼容 /chat/completions Provider 示例插件",
    capabilities=[PluginCapability.PROVIDER],
)


def _normalize_endpoint(base_url: str) -> str:
    candidate = base_url.strip().rstrip("/")
    parts = urlsplit(candidate)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ConfigError(f"{BASE_URL_ENV} 必须是 http:// 或 https:// 开头的绝对地址")
    if parts.username is not None or parts.password is not None:
        raise ConfigError(f"{BASE_URL_ENV} 不能包含用户名或密码")
    if parts.query or parts.fragment:
        raise ConfigError(f"{BASE_URL_ENV} 不能包含查询字符串或片段")
    if candidate.endswith("/chat/completions"):
        return candidate
    return candidate + "/chat/completions"


def _usage_int(value: object, name: str) -> int:
    if value is None:
        return 0
    if isinstance(value, bool):
        raise OutputParseError(f"openai_compat usage.{name} 不是数字")
    if isinstance(value, float) and not value.is_integer():
        raise OutputParseError(f"openai_compat usage.{name} 不是整数")
    try:
        number = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise OutputParseError(f"openai_compat usage.{name} 不是数字") from exc
    if number < 0:
        raise OutputParseError(f"openai_compat usage.{name} 不能为负数")
    return number


def _parse_usage(raw: object) -> tuple[TokenUsage, dict[str, Any] | None]:
    if raw is None:
        return TokenUsage(), None
    if not isinstance(raw, dict):
        raise OutputParseError("openai_compat usage 必须是 JSON 对象")
    prompt = _usage_int(raw.get("prompt_tokens"), "prompt_tokens")
    completion = _usage_int(raw.get("completion_tokens"), "completion_tokens")
    cached_raw = raw.get("prompt_cache_hit_tokens")
    if cached_raw is None:
        prompt_details = raw.get("prompt_tokens_details")
        if isinstance(prompt_details, dict):
            cached_raw = prompt_details.get("cached_tokens")
    cached = _usage_int(cached_raw, "cached_tokens")
    reasoning: object = None
    completion_details = raw.get("completion_tokens_details")
    if isinstance(completion_details, dict):
        reasoning = completion_details.get("reasoning_tokens")
    reasoning_tokens = _usage_int(reasoning, "reasoning_tokens")
    if cached > prompt:
        raise OutputParseError("openai_compat usage.cached_tokens 不能大于 prompt_tokens")
    try:
        usage = TokenUsage(
            input_tokens=prompt,
            cached_input_tokens=cached,
            output_tokens=completion,
            reasoning_tokens=reasoning_tokens,
        )
    except ValidationError as exc:
        raise OutputParseError("openai_compat usage 不满足 TokenUsage 契约") from exc
    return usage, dict(raw)


def _parse_tool_arguments(raw: object, *, call_id: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        if not raw.strip():
            return {}
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise OutputParseError(
                f"工具调用 {call_id} 的 arguments 不是合法 JSON",
                details={"tool_call_id": call_id},
            ) from exc
        if not isinstance(parsed, dict):
            raise OutputParseError(
                f"工具调用 {call_id} 的 arguments 必须是 JSON 对象",
                details={"tool_call_id": call_id},
            )
        return parsed
    raise OutputParseError(
        f"工具调用 {call_id} 的 arguments 类型不受支持",
        details={"tool_call_id": call_id},
    )


class OpenAICompatProvider(ChatProvider):
    """Single-attempt client for OpenAI-compatible Chat Completions endpoints."""

    name = PROVIDER_NAME

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str = "",
        timeout_seconds: float = 600.0,
        connect_timeout_seconds: float = 10.0,
        transport: httpx.AsyncBaseTransport | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if timeout_seconds <= 0 or connect_timeout_seconds <= 0:
            raise ConfigError("openai_compat 超时时间必须大于 0")
        if client is not None and transport is not None:
            raise ValueError("client 与 transport 不能同时提供")
        self._endpoint = _normalize_endpoint(base_url)
        self._api_key = api_key.strip()
        self._owns_client = client is None
        if client is not None:
            self._client = client
        else:
            timeout = httpx.Timeout(timeout_seconds, connect=connect_timeout_seconds)
            self._client = httpx.AsyncClient(
                timeout=timeout,
                headers={"Accept": "application/json"},
                transport=transport,
            )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _serialize_message(self, message: ChatMessage) -> dict[str, Any]:
        if message.role is MessageRole.ASSISTANT:
            data: dict[str, Any] = {
                "role": "assistant",
                "content": message.content,
            }
            if message.tool_calls:
                data["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": json.dumps(call.arguments, ensure_ascii=False),
                        },
                    }
                    for call in message.tool_calls
                ]
            if message.reasoning_content is not None:
                data["reasoning_content"] = message.reasoning_content
            return data
        if message.role is MessageRole.TOOL:
            return {
                "role": "tool",
                "tool_call_id": message.tool_call_id,
                "content": message.content,
            }
        return {"role": message.role.value, "content": message.content}

    def _build_payload(self, request: LLMRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [self._serialize_message(message) for message in request.messages],
            "max_tokens": request.max_tokens,
            "stream": False,
        }
        if request.response_format is ResponseFormat.JSON_OBJECT:
            payload["response_format"] = {"type": "json_object"}
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    },
                }
                for tool in request.tools
            ]
            if request.tool_choice is not None:
                payload["tool_choice"] = request.tool_choice
        return payload

    async def complete(self, request: LLMRequest) -> LLMResponse:
        payload = self._build_payload(request)
        started = time.perf_counter()
        try:
            response = await self._client.post(
                self._endpoint,
                json=payload,
                headers=self._headers(),
            )
        except httpx.TimeoutException as exc:
            raise TransientProviderError(
                f"openai_compat 请求超时: {type(exc).__name__}",
                provider=self.name,
                model=request.model,
                details={"error_type": type(exc).__name__},
            ) from exc
        except httpx.TransportError as exc:
            raise TransientProviderError(
                f"openai_compat 网络传输失败: {type(exc).__name__}: {exc}",
                provider=self.name,
                model=request.model,
                details={"error_type": type(exc).__name__},
            ) from exc
        except httpx.HTTPError as exc:
            raise TransientProviderError(
                f"openai_compat HTTP 客户端错误: {type(exc).__name__}: {exc}",
                provider=self.name,
                model=request.model,
                details={"error_type": type(exc).__name__},
            ) from exc
        latency_ms = max(0, int((time.perf_counter() - started) * 1000))

        if not 200 <= response.status_code < 300:
            self._raise_for_error(response, request.model)
        return self._parse_response(response, request, latency_ms)

    def _raise_for_error(self, response: httpx.Response, model: str) -> None:
        try:
            body = response.json()
        except ValueError:
            body = None
        message = ""
        error_code: str | None = None
        error_type: str | None = None
        if isinstance(body, dict):
            error = body.get("error")
            if isinstance(error, dict):
                message = str(
                    error.get("message")
                    or error.get("code")
                    or error.get("type")
                    or f"HTTP {response.status_code}"
                )
                if isinstance(error.get("code"), str):
                    error_code = error["code"]
                if isinstance(error.get("type"), str):
                    error_type = error["type"]
            elif isinstance(error, str) and error.strip():
                message = error
        if not message:
            text = response.text.strip()
            message = text[:500] if text else f"HTTP {response.status_code}"
        retry_after = parse_retry_after(response.headers.get("retry-after"))
        error: ProviderError = classify_http_status(
            response.status_code,
            provider=self.name,
            model=model,
            message=message[:1000],
            retry_after_seconds=retry_after,
        )
        if error_code is not None:
            error.details["error_code"] = error_code
        if error_type is not None:
            error.details["error_type"] = error_type
        raise error

    def _parse_tool_calls(self, raw: object) -> list[ToolCall]:
        if raw is None:
            return []
        if not isinstance(raw, list):
            raise OutputParseError("openai_compat tool_calls 必须是数组")
        calls: list[ToolCall] = []
        for index, item in enumerate(raw):
            if not isinstance(item, dict):
                raise OutputParseError(f"openai_compat tool_calls[{index}] 必须是对象")
            call_id = item.get("id")
            function = item.get("function")
            if not isinstance(call_id, str) or not call_id.strip():
                raise OutputParseError(f"openai_compat tool_calls[{index}] 缺少 id")
            if not isinstance(function, dict):
                raise OutputParseError(f"openai_compat tool_calls[{index}] 缺少 function")
            name = function.get("name")
            if not isinstance(name, str) or not name.strip():
                raise OutputParseError(f"openai_compat tool_calls[{index}] 缺少 function.name")
            arguments = _parse_tool_arguments(function.get("arguments"), call_id=call_id)
            try:
                calls.append(ToolCall(id=call_id, name=name, arguments=arguments))
            except ValidationError as exc:
                raise OutputParseError(
                    f"openai_compat tool_calls[{index}] 字段不符合契约",
                    details={"tool_call_id": call_id},
                ) from exc
        return calls

    def _parse_response(
        self,
        response: httpx.Response,
        request: LLMRequest,
        latency_ms: int,
    ) -> LLMResponse:
        try:
            data = response.json()
        except ValueError as exc:
            raise OutputParseError(
                "openai_compat 返回了无法解析的 JSON 响应",
                details={"status_code": response.status_code},
            ) from exc
        if not isinstance(data, dict):
            raise OutputParseError("openai_compat 响应必须是 JSON 对象")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise OutputParseError("openai_compat 响应缺少 choices[0]")
        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, dict):
            raise OutputParseError("openai_compat 响应缺少 choices[0].message")

        raw_content = message.get("content")
        if raw_content is None:
            content = ""
        elif isinstance(raw_content, str):
            content = raw_content
        else:
            raise OutputParseError("openai_compat message.content 必须是字符串或 null")

        raw_reasoning = message.get("reasoning_content")
        if raw_reasoning is not None and not isinstance(raw_reasoning, str):
            raise OutputParseError("openai_compat message.reasoning_content 必须是字符串或 null")

        tool_calls = self._parse_tool_calls(message.get("tool_calls"))
        finish_reason = map_finish_reason(choice.get("finish_reason"))
        usage, raw_usage = _parse_usage(data.get("usage"))
        raw_id = data.get("id")
        request_id = raw_id if isinstance(raw_id, str) and raw_id else None
        raw_model = data.get("model")
        model_name = (
            raw_model if isinstance(raw_model, str) and raw_model.strip() else request.model
        )
        try:
            return LLMResponse(
                provider=self.name,
                model=model_name,
                content=content,
                reasoning_content=raw_reasoning,
                tool_calls=tool_calls,
                finish_reason=finish_reason,
                usage=usage,
                request_id=request_id,
                latency_ms=latency_ms,
                raw_usage=raw_usage,
            )
        except ValidationError as exc:
            first = exc.errors()[0].get("msg", "invalid") if exc.errors() else "invalid"
            raise OutputParseError(f"openai_compat 响应字段不符合契约: {first}") from exc


def factory(settings: Any) -> OpenAICompatProvider:
    base_url = os.environ.get(BASE_URL_ENV, "").strip()
    if not base_url:
        raise ConfigError(f"未设置 {BASE_URL_ENV}；请在 .env 或环境变量中配置 OpenAI 兼容服务地址")
    api_key = os.environ.get(API_KEY_ENV, "").strip()
    return OpenAICompatProvider(
        base_url=base_url,
        api_key=api_key,
        timeout_seconds=settings.llm_timeout_seconds,
        connect_timeout_seconds=settings.llm_connect_timeout_seconds,
    )


def register(api: PluginAPI) -> None:
    api.register_provider(PROVIDER_NAME, factory)
