"""DeepSeek Chat Completions provider.

Implements one normalized completion attempt against ``POST /chat/completions``
using the OpenAI-compatible DeepSeek API. Request parameters (thinking mode,
reasoning effort, JSON output, tools, usage) follow the official DeepSeek API
documentation verified on 2026-12-20. The provider does not retry on its own and
never logs API keys or full message bodies.
"""

from __future__ import annotations

import json
import time
from typing import Any
from urllib.parse import urlsplit

import httpx
from pydantic import ValidationError

from ant_nest.config import Settings
from ant_nest.errors import (
    ConfigError,
    OutputParseError,
    ProviderError,
    TransientProviderError,
)
from ant_nest.providers.base import (
    ChatMessage,
    ChatProvider,
    DeltaCallback,
    FinishReason,
    LLMRequest,
    LLMResponse,
    MessageRole,
    ToolCall,
    classify_http_status,
    map_finish_reason,
    parse_retry_after,
)
from ant_nest.schemas.usage import TokenUsage

_CHAT_COMPLETIONS_PATH = "chat/completions"


def _normalize_base_url(base_url: str) -> str:
    candidate = base_url.strip().rstrip("/")
    parts = urlsplit(candidate)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ConfigError("DeepSeek base_url 必须是 http:// 或 https:// 开头的绝对地址")
    if parts.username is not None or parts.password is not None:
        raise ConfigError("DeepSeek base_url 不能包含用户名或密码")
    if parts.query or parts.fragment:
        raise ConfigError("DeepSeek base_url 不能包含查询字符串或片段")
    return candidate


def _usage_int(value: object, name: str) -> int:
    if value is None:
        return 0
    if isinstance(value, bool):
        raise OutputParseError(f"DeepSeek usage.{name} 不是数字")
    if isinstance(value, float) and not value.is_integer():
        raise OutputParseError(f"DeepSeek usage.{name} 不是整数")
    try:
        number = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise OutputParseError(f"DeepSeek usage.{name} 不是数字") from exc
    if number < 0:
        raise OutputParseError(f"DeepSeek usage.{name} 不能为负数")
    return number


def _parse_usage(raw: object) -> tuple[TokenUsage, dict[str, Any] | None]:
    if raw is None:
        return TokenUsage(), None
    if not isinstance(raw, dict):
        raise OutputParseError("DeepSeek usage 必须是 JSON 对象")
    prompt = _usage_int(raw.get("prompt_tokens"), "prompt_tokens")
    completion = _usage_int(raw.get("completion_tokens"), "completion_tokens")
    cached_raw = raw.get("prompt_cache_hit_tokens")
    if cached_raw is None:
        prompt_details = raw.get("prompt_tokens_details")
        if isinstance(prompt_details, dict):
            cached_raw = prompt_details.get("cached_tokens")
    cached = _usage_int(cached_raw, "prompt_cache_hit_tokens")
    reasoning_raw: object = None
    completion_details = raw.get("completion_tokens_details")
    if isinstance(completion_details, dict):
        reasoning_raw = completion_details.get("reasoning_tokens")
    reasoning = _usage_int(reasoning_raw, "reasoning_tokens")
    if cached > prompt:
        raise OutputParseError(
            "DeepSeek usage.prompt_cache_hit_tokens 不能大于 prompt_tokens"
        )
    try:
        usage = TokenUsage(
            input_tokens=prompt,
            cached_input_tokens=cached,
            output_tokens=completion,
            reasoning_tokens=reasoning,
        )
    except ValidationError as exc:
        raise OutputParseError("DeepSeek usage 不满足 TokenUsage 契约") from exc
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


class DeepSeekProvider(ChatProvider):
    """Async DeepSeek Chat Completions client (single attempt per call)."""

    name = "deepseek"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.deepseek.com",
        timeout_seconds: float = 600.0,
        connect_timeout_seconds: float = 10.0,
        transport: httpx.AsyncBaseTransport | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        key = api_key.strip()
        if not key:
            raise ConfigError("DeepSeekProvider 需要非空的 api_key")
        normalized_base = _normalize_base_url(base_url)
        if timeout_seconds <= 0 or connect_timeout_seconds <= 0:
            raise ConfigError("DeepSeek 超时时间必须大于 0")
        if client is not None and transport is not None:
            raise ValueError("client 与 transport 不能同时提供")

        self._api_key = key
        self._base_url = normalized_base
        self._owns_client = client is None
        if client is not None:
            self._client = client
        else:
            timeout = httpx.Timeout(
                timeout_seconds, connect=connect_timeout_seconds
            )
            self._client = httpx.AsyncClient(
                base_url=normalized_base + "/",
                timeout=timeout,
                transport=transport,
                headers={"Accept": "application/json"},
            )

    @property
    def base_url(self) -> str:
        return self._base_url

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> "DeepSeekProvider":
        return cls(
            api_key=settings.require_deepseek_api_key(),
            base_url=settings.deepseek_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
            connect_timeout_seconds=settings.llm_connect_timeout_seconds,
            transport=transport,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "application/json",
        }

    # ------------------------------------------------------------------ request building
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
            "messages": [self._serialize_message(m) for m in request.messages],
            "max_tokens": request.max_tokens,
            "stream": False,
            "thinking": {
                "type": "enabled" if request.thinking else "disabled"
            },
            "response_format": {"type": request.response_format.value},
        }
        if request.thinking:
            # Temperature/top_p have no effect in thinking mode; omitting them
            # keeps requests explicit and avoids relying on ignored parameters.
            payload["reasoning_effort"] = request.reasoning_effort or "high"
        else:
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

    # ------------------------------------------------------------------ HTTP
    async def complete(self, request: LLMRequest) -> LLMResponse:
        payload = self._build_payload(request)
        started = time.perf_counter()
        try:
            response = await self._client.post(
                _CHAT_COMPLETIONS_PATH,
                json=payload,
                headers=self._headers(),
            )
        except httpx.TimeoutException as exc:
            raise TransientProviderError(
                f"DeepSeek 请求超时: {type(exc).__name__}",
                provider=self.name,
                model=request.model,
                details={"error_type": type(exc).__name__},
            ) from exc
        except httpx.TransportError as exc:
            raise TransientProviderError(
                f"DeepSeek 网络传输失败: {type(exc).__name__}: {exc}",
                provider=self.name,
                model=request.model,
                details={"error_type": type(exc).__name__},
            ) from exc
        except httpx.HTTPError as exc:
            raise TransientProviderError(
                f"DeepSeek HTTP 客户端错误: {type(exc).__name__}: {exc}",
                provider=self.name,
                model=request.model,
                details={"error_type": type(exc).__name__},
            ) from exc
        latency_ms = max(0, int((time.perf_counter() - started) * 1000))

        if not 200 <= response.status_code < 300:
            self._raise_for_error(response, request.model)
        return self._parse_response(response, request, latency_ms)

    async def complete_stream(
        self, request: LLMRequest, on_delta: DeltaCallback
    ) -> LLMResponse:
        """Stream an OpenAI-compatible SSE completion and return its full response."""
        if request.tools:
            response = await self.complete(request)
            if response.content:
                await on_delta(response.content)
            return response
        payload = self._build_payload(request)
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}
        started = time.perf_counter()
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        raw_usage_dict: object = None
        finish_reason: FinishReason = FinishReason.UNKNOWN
        model_name = request.model
        request_id: str | None = None
        try:
            async with self._client.stream(
                "POST", _CHAT_COMPLETIONS_PATH, json=payload, headers=self._headers()
            ) as response:
                if not 200 <= response.status_code < 300:
                    await response.aread()
                    self._raise_for_error(response, request.model)
                async for line in response.aiter_lines():
                    stripped = line.strip()
                    if not stripped or not stripped.startswith("data:"):
                        continue
                    data = stripped[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError as exc:
                        raise OutputParseError(
                            "DeepSeek 流式响应包含无法解析的 JSON"
                        ) from exc
                    if not isinstance(chunk, dict):
                        continue
                    if isinstance(chunk.get("id"), str) and chunk["id"]:
                        request_id = chunk["id"]
                    raw_model = chunk.get("model")
                    if isinstance(raw_model, str) and raw_model.strip():
                        model_name = raw_model
                    if chunk.get("usage") is not None:
                        raw_usage_dict = chunk["usage"]
                    choices = chunk.get("choices")
                    if not isinstance(choices, list) or not choices:
                        continue
                    choice = choices[0]
                    if not isinstance(choice, dict):
                        continue
                    delta = choice.get("delta")
                    if isinstance(delta, dict):
                        text = delta.get("content")
                        if isinstance(text, str) and text:
                            content_parts.append(text)
                            await on_delta(text)
                        reasoning = delta.get("reasoning_content")
                        if isinstance(reasoning, str) and reasoning:
                            reasoning_parts.append(reasoning)
                    raw_finish = choice.get("finish_reason")
                    if raw_finish is not None:
                        finish_reason = map_finish_reason(raw_finish)
        except httpx.TimeoutException as exc:
            raise TransientProviderError(
                f"DeepSeek 请求超时: {type(exc).__name__}",
                provider=self.name,
                model=request.model,
                details={"error_type": type(exc).__name__},
            ) from exc
        except httpx.TransportError as exc:
            raise TransientProviderError(
                f"DeepSeek 网络传输失败: {type(exc).__name__}: {exc}",
                provider=self.name,
                model=request.model,
                details={"error_type": type(exc).__name__},
            ) from exc
        except httpx.HTTPError as exc:
            raise TransientProviderError(
                f"DeepSeek HTTP 客户端错误: {type(exc).__name__}: {exc}",
                provider=self.name,
                model=request.model,
                details={"error_type": type(exc).__name__},
            ) from exc
        latency_ms = max(0, int((time.perf_counter() - started) * 1000))
        usage, raw_usage = _parse_usage(raw_usage_dict)
        reasoning_text = "".join(reasoning_parts) or None
        try:
            return LLMResponse(
                provider=self.name,
                model=model_name,
                content="".join(content_parts),
                reasoning_content=reasoning_text,
                finish_reason=finish_reason,
                usage=usage,
                request_id=request_id,
                latency_ms=latency_ms,
                raw_usage=raw_usage,
            )
        except ValidationError as exc:
            first = exc.errors()[0].get("msg", "invalid") if exc.errors() else "invalid"
            raise OutputParseError(f"DeepSeek 流式响应字段不符合契约: {first}") from exc

    def _extract_error(
        self, response: httpx.Response
    ) -> tuple[str, str | None, str | None]:
        try:
            payload = response.json()
        except ValueError:
            payload = None
        if isinstance(payload, dict):
            error = payload.get("error")
            if isinstance(error, dict):
                raw_message = (
                    error.get("message")
                    or error.get("code")
                    or error.get("type")
                    or f"HTTP {response.status_code}"
                )
                code = error.get("code") if isinstance(error.get("code"), str) else None
                error_type = (
                    error.get("type") if isinstance(error.get("type"), str) else None
                )
                return str(raw_message)[:1000], code, error_type
            if isinstance(error, str) and error.strip():
                return error.strip()[:1000], None, None
        text = response.text.strip()
        return (text[:500] if text else f"HTTP {response.status_code}"), None, None

    def _raise_for_error(self, response: httpx.Response, model: str) -> None:
        message, error_code, error_type = self._extract_error(response)
        retry_after = parse_retry_after(response.headers.get("retry-after"))
        error: ProviderError = classify_http_status(
            response.status_code,
            provider=self.name,
            model=model,
            message=message,
            retry_after_seconds=retry_after,
        )
        if error_code is not None:
            error.details["error_code"] = error_code
        if error_type is not None:
            error.details["error_type"] = error_type
        raise error

    # ------------------------------------------------------------------ response parsing
    def _parse_tool_calls(self, raw: object) -> list[ToolCall]:
        if raw is None:
            return []
        if not isinstance(raw, list):
            raise OutputParseError("DeepSeek tool_calls 必须是数组")
        calls: list[ToolCall] = []
        for index, item in enumerate(raw):
            if not isinstance(item, dict):
                raise OutputParseError(f"DeepSeek tool_calls[{index}] 必须是对象")
            call_id = item.get("id")
            function = item.get("function")
            if not isinstance(call_id, str) or not call_id.strip():
                raise OutputParseError(f"DeepSeek tool_calls[{index}] 缺少 id")
            if not isinstance(function, dict):
                raise OutputParseError(f"DeepSeek tool_calls[{index}] 缺少 function")
            name = function.get("name")
            if not isinstance(name, str) or not name.strip():
                raise OutputParseError(f"DeepSeek tool_calls[{index}] 缺少 function.name")
            arguments = _parse_tool_arguments(
                function.get("arguments"), call_id=call_id
            )
            try:
                calls.append(ToolCall(id=call_id, name=name, arguments=arguments))
            except ValidationError as exc:
                raise OutputParseError(
                    f"DeepSeek tool_calls[{index}] 字段不符合契约",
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
                "DeepSeek 返回了无法解析的 JSON 响应",
                details={"status_code": response.status_code},
            ) from exc
        if not isinstance(data, dict):
            raise OutputParseError("DeepSeek 响应必须是 JSON 对象")

        choices = data.get("choices")
        if (
            not isinstance(choices, list)
            or not choices
            or not isinstance(choices[0], dict)
        ):
            raise OutputParseError("DeepSeek 响应缺少 choices[0]")
        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, dict):
            raise OutputParseError("DeepSeek 响应缺少 choices[0].message")

        raw_content = message.get("content")
        if raw_content is None:
            content = ""
        elif isinstance(raw_content, str):
            content = raw_content
        else:
            raise OutputParseError("DeepSeek message.content 必须是字符串或 null")

        raw_reasoning = message.get("reasoning_content")
        if raw_reasoning is not None and not isinstance(raw_reasoning, str):
            raise OutputParseError(
                "DeepSeek message.reasoning_content 必须是字符串或 null"
            )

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
            raise OutputParseError(f"DeepSeek 响应字段不符合契约: {first}") from exc


__all__ = ["DeepSeekProvider"]
