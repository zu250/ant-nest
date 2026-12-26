"""Ollama local provider using the native ``/api/chat`` endpoint.

Implements one normalized completion attempt and model discovery via
``/api/tags``. Request/response fields follow the official Ollama API verified
on 2026-12-20: ``format`` accepts ``"json"`` or a JSON Schema object, tools use
``{"type": "function", "function": {...}}``, tool results are sent back with
``role="tool"`` and ``tool_name``, thinking output is returned in
``message.thinking`` and usage comes from ``prompt_eval_count``/``eval_count``/
``prompt_eval_cached_count`` plus nanosecond durations.

Ollama tool calls do not carry stable ids; the provider synthesizes ids of the
form ``ollama_call_<index>`` so they can be correlated with tool results in the
normalized conversation. ``reasoning_effort`` level names are model-specific in
Ollama and are intentionally not forwarded; the boolean thinking switch is.
"""

from __future__ import annotations

import json
import time
from typing import Annotated, Any
from urllib.parse import urlsplit

import httpx
from pydantic import Field, StringConstraints, ValidationError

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
    ResponseFormat,
    ToolCall,
    classify_http_status,
    map_finish_reason,
    parse_retry_after,
)
from ant_nest.schemas.common import AntModel
from ant_nest.schemas.usage import TokenUsage

_METRIC_KEYS = (
    "prompt_eval_count",
    "eval_count",
    "prompt_eval_cached_count",
    "total_duration",
    "load_duration",
    "prompt_eval_duration",
    "eval_duration",
)


class OllamaModelInfo(AntModel):
    """One model reported by ``GET /api/tags``."""

    name: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)
    ]
    model: (
        Annotated[
            str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)
        ]
        | None
    ) = None
    size: int | None = Field(default=None, ge=0)
    digest: str | None = Field(default=None, max_length=300)
    modified_at: str | None = Field(default=None, max_length=100)
    details: dict[str, Any] | None = None


def _normalize_base_url(base_url: str) -> str:
    candidate = base_url.strip().rstrip("/")
    if candidate.endswith("/api"):
        candidate = candidate[: -len("/api")].rstrip("/")
    parts = urlsplit(candidate)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ConfigError("Ollama base_url 必须是 http:// 或 https:// 开头的绝对地址")
    if parts.username is not None or parts.password is not None:
        raise ConfigError("Ollama base_url 不能包含用户名或密码")
    if parts.query or parts.fragment:
        raise ConfigError("Ollama base_url 不能包含查询字符串或片段")
    return candidate


def _normalize_model_name(name: str) -> str:
    value = name.strip()
    return value[: -len(":latest")] if value.endswith(":latest") else value


def _metric_int(value: object, name: str) -> int:
    if value is None:
        return 0
    if isinstance(value, bool):
        raise OutputParseError(f"Ollama {name} 不是数字")
    if isinstance(value, float) and not value.is_integer():
        raise OutputParseError(f"Ollama {name} 不是整数")
    try:
        number = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise OutputParseError(f"Ollama {name} 不是数字") from exc
    if number < 0:
        raise OutputParseError(f"Ollama {name} 不能为负数")
    return number


def _parse_metrics(data: dict[str, Any]) -> tuple[TokenUsage, dict[str, Any] | None]:
    prompt = _metric_int(data.get("prompt_eval_count"), "prompt_eval_count")
    cached = _metric_int(
        data.get("prompt_eval_cached_count"), "prompt_eval_cached_count"
    )
    completion = _metric_int(data.get("eval_count"), "eval_count")
    if cached > prompt:
        raise OutputParseError(
            "Ollama prompt_eval_cached_count 不能大于 prompt_eval_count"
        )
    usage = TokenUsage(
        input_tokens=prompt,
        cached_input_tokens=cached,
        output_tokens=completion,
        reasoning_tokens=0,
    )
    raw_usage = {
        key: data[key] for key in _METRIC_KEYS if data.get(key) is not None
    }
    return usage, raw_usage or None


def _parse_tool_arguments(raw: object, *, index: int) -> dict[str, Any]:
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
                f"Ollama tool_calls[{index}] 的 arguments 不是合法 JSON"
            ) from exc
        if not isinstance(parsed, dict):
            raise OutputParseError(
                f"Ollama tool_calls[{index}] 的 arguments 必须是 JSON 对象"
            )
        return parsed
    raise OutputParseError(f"Ollama tool_calls[{index}] 的 arguments 类型不受支持")


class OllamaProvider(ChatProvider):
    """Async Ollama provider (single attempt per chat call, no gateway retries)."""

    name = "ollama"

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434",
        timeout_seconds: float = 600.0,
        connect_timeout_seconds: float = 10.0,
        num_ctx: int | None = None,
        keep_alive: str | int | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        normalized_base = _normalize_base_url(base_url)
        if timeout_seconds <= 0 or connect_timeout_seconds <= 0:
            raise ConfigError("Ollama 超时时间必须大于 0")
        if num_ctx is not None and num_ctx <= 0:
            raise ConfigError("Ollama num_ctx 必须大于 0")
        if client is not None and transport is not None:
            raise ValueError("client 与 transport 不能同时提供")

        self._base_url = normalized_base
        self._num_ctx = num_ctx
        self._keep_alive = keep_alive
        self._owns_client = client is None
        if client is not None:
            self._client = client
        else:
            timeout = httpx.Timeout(
                timeout_seconds, connect=connect_timeout_seconds
            )
            self._client = httpx.AsyncClient(
                timeout=timeout,
                transport=transport,
                headers={"Accept": "application/json"},
            )

    @property
    def base_url(self) -> str:
        return self._base_url

    def set_keep_alive(self, keep_alive: str | int | None) -> None:
        """Update retention for subsequent calls (used by the resource-aware warmer)."""
        if isinstance(keep_alive, str):
            keep_alive = keep_alive.strip()
            if not keep_alive:
                raise ValueError("Ollama keep_alive 不能为空")
        self._keep_alive = keep_alive

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> "OllamaProvider":
        return cls(
            base_url=settings.ollama_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
            connect_timeout_seconds=settings.llm_connect_timeout_seconds,
            num_ctx=settings.ollama_num_ctx,
            keep_alive=settings.ollama_keep_alive,
            transport=transport,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        return {"Accept": "application/json"}

    # ------------------------------------------------------------------ request building
    def _serialize_messages(self, messages: list[ChatMessage]) -> list[dict[str, Any]]:
        serialized: list[dict[str, Any]] = []
        tool_names: dict[str, str] = {}
        for message in messages:
            if message.role is MessageRole.ASSISTANT:
                data: dict[str, Any] = {
                    "role": "assistant",
                    "content": message.content or "",
                }
                if message.tool_calls:
                    calls: list[dict[str, Any]] = []
                    for call in message.tool_calls:
                        tool_names[call.id] = call.name
                        calls.append(
                            {
                                "type": "function",
                                "function": {
                                    "name": call.name,
                                    "arguments": call.arguments,
                                },
                            }
                        )
                    data["tool_calls"] = calls
                if message.reasoning_content is not None:
                    data["thinking"] = message.reasoning_content
                serialized.append(data)
            elif message.role is MessageRole.TOOL:
                tool_name = tool_names.get(message.tool_call_id or "")
                if tool_name is None:
                    raise ValueError(
                        "Ollama tool 消息的 tool_call_id 无法匹配之前的 assistant tool_calls"
                    )
                serialized.append(
                    {
                        "role": "tool",
                        "tool_name": tool_name,
                        "content": message.content,
                    }
                )
            else:
                serialized.append(
                    {"role": message.role.value, "content": message.content}
                )
        return serialized

    def _build_payload(self, request: LLMRequest) -> dict[str, Any]:
        options: dict[str, Any] = {"num_predict": request.max_tokens}
        if self._num_ctx is not None:
            options["num_ctx"] = self._num_ctx
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if request.top_p is not None:
            options["top_p"] = request.top_p

        payload: dict[str, Any] = {
            "model": request.model,
            "messages": self._serialize_messages(request.messages),
            "stream": False,
            "think": request.thinking,
            "options": options,
        }
        if request.response_format is ResponseFormat.JSON_OBJECT:
            payload["format"] = (
                request.json_schema if request.json_schema is not None else "json"
            )
        if request.tools and request.tool_choice != "none":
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
        if self._keep_alive is not None:
            payload["keep_alive"] = self._keep_alive
        return payload

    # ------------------------------------------------------------------ HTTP
    def _transport_error(
        self, exc: httpx.HTTPError, *, model: str, action: str
    ) -> TransientProviderError:
        if isinstance(exc, httpx.TimeoutException):
            message = f"Ollama {action} 请求超时: {type(exc).__name__}"
        else:
            message = (
                f"无法连接 Ollama 服务 ({self._base_url})"
                f"（{action}，{type(exc).__name__}）: {exc}"
            )
        return TransientProviderError(
            message,
            provider=self.name,
            model=model,
            details={"error_type": type(exc).__name__},
        )

    def _extract_error(self, response: httpx.Response) -> tuple[str, str | None]:
        try:
            payload = response.json()
        except ValueError:
            payload = None
        if isinstance(payload, dict):
            error = payload.get("error")
            if isinstance(error, str) and error.strip():
                return error.strip()[:1000], None
            if isinstance(error, dict):
                raw_message = (
                    error.get("message")
                    or error.get("code")
                    or f"HTTP {response.status_code}"
                )
                code = error.get("code") if isinstance(error.get("code"), str) else None
                return str(raw_message)[:1000], code
        text = response.text.strip()
        return (text[:500] if text else f"HTTP {response.status_code}"), None

    def _raise_for_error(self, response: httpx.Response, model: str) -> None:
        message, error_code = self._extract_error(response)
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
        raise error

    async def complete(self, request: LLMRequest) -> LLMResponse:
        payload = self._build_payload(request)
        started = time.perf_counter()
        try:
            response = await self._client.post(
                f"{self._base_url}/api/chat",
                json=payload,
                headers=self._headers(),
            )
        except httpx.HTTPError as exc:
            raise self._transport_error(exc, model=request.model, action="chat") from exc
        latency_ms = max(0, int((time.perf_counter() - started) * 1000))

        if not 200 <= response.status_code < 300:
            self._raise_for_error(response, request.model)
        return self._parse_response(response, request, latency_ms)

    async def complete_stream(
        self, request: LLMRequest, on_delta: DeltaCallback
    ) -> LLMResponse:
        """Stream an Ollama NDJSON chat completion and return its full response."""
        if request.tools:
            response = await self.complete(request)
            if response.content:
                await on_delta(response.content)
            return response
        payload = self._build_payload(request)
        payload["stream"] = True
        started = time.perf_counter()
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        final_data: dict[str, Any] | None = None
        raw_usage: dict[str, Any] | None = None
        usage = TokenUsage()
        finish_reason: FinishReason = FinishReason.UNKNOWN
        model_name = request.model
        try:
            async with self._client.stream(
                "POST", f"{self._base_url}/api/chat", json=payload, headers=self._headers()
            ) as response:
                if not 200 <= response.status_code < 300:
                    await response.aread()
                    self._raise_for_error(response, request.model)
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise OutputParseError(
                            "Ollama 流式响应包含无法解析的 JSON"
                        ) from exc
                    if not isinstance(chunk, dict):
                        continue
                    raw_model = chunk.get("model")
                    if isinstance(raw_model, str) and raw_model.strip():
                        model_name = raw_model
                    message = chunk.get("message")
                    if isinstance(message, dict):
                        text = message.get("content")
                        if isinstance(text, str) and text:
                            content_parts.append(text)
                            await on_delta(text)
                        thinking = message.get("thinking")
                        if isinstance(thinking, str) and thinking:
                            reasoning_parts.append(thinking)
                    if chunk.get("done"):
                        final_data = chunk
                        usage, raw_usage = _parse_metrics(chunk)
                        finish_reason = map_finish_reason(chunk.get("done_reason"))
        except httpx.HTTPError as exc:
            raise self._transport_error(exc, model=request.model, action="stream chat") from exc
        latency_ms = max(0, int((time.perf_counter() - started) * 1000))
        if final_data is None and not content_parts:
            raise OutputParseError("Ollama 流式响应在结束前没有返回内容")
        try:
            return LLMResponse(
                provider=self.name,
                model=model_name,
                content="".join(content_parts),
                reasoning_content="".join(reasoning_parts) or None,
                finish_reason=finish_reason,
                usage=usage,
                latency_ms=latency_ms,
                raw_usage=raw_usage,
            )
        except ValidationError as exc:
            first = exc.errors()[0].get("msg", "invalid") if exc.errors() else "invalid"
            raise OutputParseError(f"Ollama 流式响应字段不符合契约: {first}") from exc

    async def list_models(self) -> list[OllamaModelInfo]:
        """Return models installed on the Ollama server (``GET /api/tags``)."""
        try:
            response = await self._client.get(
                f"{self._base_url}/api/tags", headers=self._headers()
            )
        except httpx.HTTPError as exc:
            raise self._transport_error(exc, model="", action="/api/tags") from exc
        if not 200 <= response.status_code < 300:
            self._raise_for_error(response, "")
        try:
            data = response.json()
        except ValueError as exc:
            raise OutputParseError("Ollama /api/tags 返回了无法解析的 JSON 响应") from exc
        if not isinstance(data, dict) or not isinstance(data.get("models"), list):
            raise OutputParseError("Ollama /api/tags 响应缺少 models 数组")

        models: list[OllamaModelInfo] = []
        for index, item in enumerate(data["models"]):
            if not isinstance(item, dict):
                raise OutputParseError(f"Ollama /api/tags models[{index}] 必须是对象")
            name = item.get("name") or item.get("model")
            if not isinstance(name, str) or not name.strip():
                raise OutputParseError(f"Ollama /api/tags models[{index}] 缺少 name")
            details = item.get("details")
            try:
                models.append(
                    OllamaModelInfo(
                        name=name,
                        model=item.get("model"),
                        size=item.get("size"),
                        digest=item.get("digest"),
                        modified_at=item.get("modified_at"),
                        details=details if isinstance(details, dict) else None,
                    )
                )
            except ValidationError as exc:
                raise OutputParseError(
                    f"Ollama /api/tags models[{index}] 字段不符合契约"
                ) from exc
        return models

    async def list_loaded_models(self) -> set[str]:
        """Return names currently loaded according to Ollama ``/api/ps``."""
        try:
            response = await self._client.get(
                f"{self._base_url}/api/ps", headers=self._headers()
            )
        except httpx.HTTPError as exc:
            raise self._transport_error(exc, model="", action="/api/ps") from exc
        if not 200 <= response.status_code < 300:
            self._raise_for_error(response, "")
        try:
            data = response.json()
        except ValueError as exc:
            raise OutputParseError("Ollama /api/ps 返回了无法解析的 JSON 响应") from exc
        if not isinstance(data, dict) or not isinstance(data.get("models"), list):
            raise OutputParseError("Ollama /api/ps 响应缺少 models 数组")
        names: set[str] = set()
        for item in data["models"]:
            if isinstance(item, dict):
                name = item.get("name") or item.get("model")
                if isinstance(name, str) and name.strip():
                    names.add(name.strip())
        return names

    async def preload(
        self,
        model: str,
        *,
        keep_alive: str | int | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        """Load a model without asking it to generate any text.

        Ollama's empty ``/api/generate`` request only initializes the runner;
        it is used as a lightweight warmup and never enters the token ledger.
        ``timeout_seconds=None`` keeps the client's configured request timeout.
        """
        if not model.strip():
            raise ValueError("Ollama 预热模型名不能为空")
        payload: dict[str, Any] = {"model": model, "stream": False}
        retention = self._keep_alive if keep_alive is None else keep_alive
        if retention is not None:
            payload["keep_alive"] = retention
        if self._num_ctx is not None:
            payload["options"] = {"num_ctx": self._num_ctx}
        try:
            response = await self._client.post(
                f"{self._base_url}/api/generate",
                json=payload,
                headers=self._headers(),
                timeout=timeout_seconds,
            )
        except httpx.HTTPError as exc:
            raise self._transport_error(exc, model=model, action="warmup") from exc
        if not 200 <= response.status_code < 300:
            self._raise_for_error(response, model)

    async def has_model(self, name: str) -> bool:
        """Check whether a model is installed, treating ``model`` and ``model:latest`` as equal."""
        wanted = _normalize_model_name(name)
        for info in await self.list_models():
            candidates = {_normalize_model_name(info.name)}
            if info.model:
                candidates.add(_normalize_model_name(info.model))
            if wanted in candidates:
                return True
        return False

    # ------------------------------------------------------------------ response parsing
    def _parse_tool_calls(self, raw: object) -> list[ToolCall]:
        if raw is None:
            return []
        if not isinstance(raw, list):
            raise OutputParseError("Ollama tool_calls 必须是数组")
        calls: list[ToolCall] = []
        seen_ids: set[str] = set()
        for index, item in enumerate(raw):
            if not isinstance(item, dict):
                raise OutputParseError(f"Ollama tool_calls[{index}] 必须是对象")
            function = item.get("function")
            if not isinstance(function, dict):
                raise OutputParseError(f"Ollama tool_calls[{index}] 缺少 function")
            name = function.get("name")
            if not isinstance(name, str) or not name.strip():
                raise OutputParseError(f"Ollama tool_calls[{index}] 缺少 function.name")
            raw_id = item.get("id")
            call_id = (
                raw_id.strip()
                if isinstance(raw_id, str) and raw_id.strip()
                else f"ollama_call_{index}"
            )
            if call_id in seen_ids:
                raise OutputParseError("Ollama tool_calls 包含重复的 id")
            seen_ids.add(call_id)
            arguments = _parse_tool_arguments(function.get("arguments"), index=index)
            try:
                calls.append(ToolCall(id=call_id, name=name, arguments=arguments))
            except ValidationError as exc:
                raise OutputParseError(
                    f"Ollama tool_calls[{index}] 字段不符合契约"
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
                "Ollama 返回了无法解析的 JSON 响应",
                details={"status_code": response.status_code},
            ) from exc
        if not isinstance(data, dict):
            raise OutputParseError("Ollama 响应必须是 JSON 对象")
        message = data.get("message")
        if not isinstance(message, dict):
            raise OutputParseError("Ollama 响应缺少 message")
        role = message.get("role")
        if role is not None and role != "assistant":
            raise OutputParseError("Ollama 响应的 message.role 必须是 assistant")

        raw_content = message.get("content")
        if raw_content is None:
            content = ""
        elif isinstance(raw_content, str):
            content = raw_content
        else:
            raise OutputParseError("Ollama message.content 必须是字符串或 null")

        raw_thinking = message.get("thinking")
        if raw_thinking is not None and not isinstance(raw_thinking, str):
            raise OutputParseError("Ollama message.thinking 必须是字符串或 null")

        tool_calls = self._parse_tool_calls(message.get("tool_calls"))
        usage, raw_usage = _parse_metrics(data)
        finish_reason = map_finish_reason(data.get("done_reason"))

        raw_model = data.get("model")
        model_name = (
            raw_model
            if isinstance(raw_model, str) and raw_model.strip()
            else request.model
        )
        try:
            return LLMResponse(
                provider=self.name,
                model=model_name,
                content=content,
                reasoning_content=raw_thinking,
                tool_calls=tool_calls,
                finish_reason=finish_reason,
                usage=usage,
                request_id=None,
                latency_ms=latency_ms,
                raw_usage=raw_usage,
            )
        except ValidationError as exc:
            first = exc.errors()[0].get("msg", "invalid") if exc.errors() else "invalid"
            raise OutputParseError(f"Ollama 响应字段不符合契约: {first}") from exc


__all__ = ["OllamaModelInfo", "OllamaProvider"]
