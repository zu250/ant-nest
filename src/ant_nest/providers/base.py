"""Provider abstraction shared by DeepSeek, Ollama and provider plugins.

The normalized request/response models hide provider-specific wire formats.
A provider performs one logical completion attempt; retries, budget metering
and ledger writes belong to the LLM gateway built on top of this interface.
"""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from enum import StrEnum
from types import TracebackType
from typing import Annotated, Any, ClassVar, Literal, Self

from pydantic import Field, StringConstraints, field_validator, model_validator

from ant_nest.errors import (
    AuthenticationError,
    InsufficientBalanceError,
    PermanentProviderError,
    ProviderError,
    RateLimitError,
    TransientProviderError,
)
from ant_nest.schemas.common import AntModel, utc_now
from ant_nest.schemas.usage import TokenUsage

TOOL_NAME_PATTERN = r"^[A-Za-z][A-Za-z0-9_-]{0,63}$"
MAX_TOOL_SCHEMA_BYTES = 20_000
MAX_JSON_SCHEMA_BYTES = 50_000
DeltaCallback = Callable[[str], Awaitable[None]]

ToolName = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=64,
        pattern=TOOL_NAME_PATTERN,
    ),
]
ModelName = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)
]


class MessageRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ResponseFormat(StrEnum):
    TEXT = "text"
    JSON_OBJECT = "json_object"


class FinishReason(StrEnum):
    STOP = "stop"
    LENGTH = "length"
    CONTENT_FILTER = "content_filter"
    TOOL_CALLS = "tool_calls"
    INSUFFICIENT_SYSTEM_RESOURCE = "insufficient_system_resource"
    ABORTED = "aborted"
    UNKNOWN = "unknown"


class ToolCall(AntModel):
    """A normalized function call requested by a model."""

    id: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)
    ]
    name: ToolName
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolDefinition(AntModel):
    """Function tool schema sent to a model provider."""

    name: ToolName
    description: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ]
    parameters: dict[str, Any]

    @field_validator("parameters")
    @classmethod
    def _check_parameters(cls, value: dict[str, Any]) -> dict[str, Any]:
        if value.get("type") != "object":
            raise ValueError("parameters 顶层 type 必须为 object")
        try:
            encoded = json.dumps(value, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"parameters 必须是可 JSON 序列化的对象: {exc}") from exc
        if len(encoded.encode("utf-8")) > MAX_TOOL_SCHEMA_BYTES:
            raise ValueError(
                f"parameters 序列化后不能超过 {MAX_TOOL_SCHEMA_BYTES} 字节"
            )
        return value


class ChatMessage(AntModel):
    """One chat message including optional assistant tool calls and reasoning.

    ``reasoning_content`` is kept in memory so DeepSeek thinking-mode tool
    loops can pass it back on follow-up requests; callers must never persist
    or log it as shared memory.
    """

    role: MessageRole
    content: str | None = Field(default=None, max_length=500_000)
    tool_calls: list[ToolCall] = Field(default_factory=list, max_length=20)
    tool_call_id: str | None = Field(default=None, max_length=128)
    reasoning_content: str | None = Field(default=None, max_length=500_000)

    @field_validator("tool_calls")
    @classmethod
    def _unique_tool_call_ids(cls, calls: list[ToolCall]) -> list[ToolCall]:
        ids = [call.id for call in calls]
        if len(ids) != len(set(ids)):
            raise ValueError("同一 assistant 消息中的 tool_calls id 不能重复")
        return calls

    @model_validator(mode="after")
    def _check_role_fields(self) -> "ChatMessage":
        if self.role is MessageRole.ASSISTANT:
            if self.tool_call_id is not None:
                raise ValueError("assistant 消息不能设置 tool_call_id")
            if self.content is None and not self.tool_calls:
                raise ValueError("assistant 消息必须包含 content 或 tool_calls")
            if (
                self.content is not None
                and not self.content.strip()
                and not self.tool_calls
            ):
                raise ValueError("assistant 消息没有 tool_calls 时 content 不能为空")
        elif self.role is MessageRole.TOOL:
            if not self.tool_call_id:
                raise ValueError("tool 消息必须设置 tool_call_id")
            if self.tool_calls:
                raise ValueError("tool 消息不能包含 tool_calls")
            if self.reasoning_content is not None:
                raise ValueError("tool 消息不能包含 reasoning_content")
            if self.content is None or not self.content.strip():
                raise ValueError("tool 消息必须包含非空 content")
        else:
            if self.tool_calls:
                raise ValueError("仅 assistant 消息可以包含 tool_calls")
            if self.tool_call_id is not None:
                raise ValueError("仅 tool 消息可以设置 tool_call_id")
            if self.reasoning_content is not None:
                raise ValueError("仅 assistant 消息可以包含 reasoning_content")
            if self.content is None or not self.content.strip():
                raise ValueError(f"{self.role.value} 消息必须包含非空 content")
        return self


class LLMRequest(AntModel):
    """Normalized single-attempt completion request."""

    model: ModelName
    messages: list[ChatMessage] = Field(min_length=1, max_length=200)
    max_tokens: int = Field(ge=1, le=1_000_000)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    response_format: ResponseFormat = ResponseFormat.TEXT
    json_schema: dict[str, Any] | None = None
    thinking: bool = False
    reasoning_effort: Literal["low", "high", "max"] | None = None
    tools: list[ToolDefinition] = Field(default_factory=list, max_length=32)
    tool_choice: Literal["auto", "none"] | None = None

    @field_validator("tools")
    @classmethod
    def _unique_tool_names(cls, tools: list[ToolDefinition]) -> list[ToolDefinition]:
        names = [tool.name for tool in tools]
        if len(names) != len(set(names)):
            raise ValueError("tools 名称不能重复")
        return tools

    @model_validator(mode="after")
    def _check_consistency(self) -> "LLMRequest":
        if not self.thinking and self.reasoning_effort is not None:
            raise ValueError("reasoning_effort 只能在 thinking=true 时设置")
        if self.tool_choice is not None and not self.tools:
            raise ValueError("设置 tool_choice 时必须提供 tools")
        if self.json_schema is not None:
            if self.response_format is not ResponseFormat.JSON_OBJECT:
                raise ValueError(
                    "json_schema 只能在 response_format=json_object 时提供"
                )
            if self.json_schema.get("type") != "object":
                raise ValueError("json_schema 顶层 type 必须为 object")
            try:
                encoded = json.dumps(
                    self.json_schema, ensure_ascii=False, sort_keys=True
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"json_schema 必须是可 JSON 序列化的对象: {exc}") from exc
            if len(encoded.encode("utf-8")) > MAX_JSON_SCHEMA_BYTES:
                raise ValueError(
                    f"json_schema 序列化后不能超过 {MAX_JSON_SCHEMA_BYTES} 字节"
                )
        return self


class LLMResponse(AntModel):
    """Normalized single-attempt completion result."""

    provider: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
    ]
    model: ModelName
    content: str = Field(default="", max_length=500_000)
    reasoning_content: str | None = Field(default=None, max_length=1_000_000)
    tool_calls: list[ToolCall] = Field(default_factory=list, max_length=20)
    finish_reason: FinishReason
    usage: TokenUsage = Field(default_factory=TokenUsage)
    request_id: str | None = Field(default=None, max_length=200)
    latency_ms: int = Field(default=0, ge=0)
    raw_usage: dict[str, Any] | None = None


def map_finish_reason(value: object) -> FinishReason:
    """Map a provider finish reason to :class:`FinishReason`."""
    if isinstance(value, str):
        try:
            return FinishReason(value)
        except ValueError:
            return FinishReason.UNKNOWN
    return FinishReason.UNKNOWN


def parse_retry_after(
    value: str | None, *, now: datetime | None = None
) -> float | None:
    """Parse ``Retry-After`` seconds or HTTP-date into a non-negative delay."""
    if value is None:
        return None
    raw = value.strip()
    if not raw:
        return None
    try:
        seconds = float(raw)
    except ValueError:
        try:
            when = parsedate_to_datetime(raw)
        except (TypeError, ValueError):
            return None
        if when is None:
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        base = (now or utc_now()).astimezone(timezone.utc)
        return max(0.0, (when.astimezone(timezone.utc) - base).total_seconds())
    if not math.isfinite(seconds):
        return None
    return max(0.0, seconds)


def classify_http_status(
    status_code: int,
    *,
    provider: str,
    model: str,
    message: str,
    retry_after_seconds: float | None = None,
) -> ProviderError:
    """Map an HTTP failure status to the domain provider-error hierarchy."""
    detail = message.strip()[:1000] if message else ""
    text = (
        f"{provider} 请求失败 (HTTP {status_code}): {detail}"
        if detail
        else f"{provider} 请求失败 (HTTP {status_code})"
    )
    common: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "status_code": status_code,
        "retry_after_seconds": retry_after_seconds,
    }
    if status_code in (401, 403):
        return AuthenticationError(text, **common)
    if status_code == 402:
        return InsufficientBalanceError(text, **common)
    if status_code == 429:
        return RateLimitError(text, **common)
    if status_code in (408, 425) or 500 <= status_code <= 599:
        return TransientProviderError(text, **common)
    return PermanentProviderError(text, **common)


class ChatProvider(ABC):
    """Replaceable model-provider interface."""

    name: ClassVar[str] = "provider"

    @abstractmethod
    async def complete(self, request: LLMRequest) -> LLMResponse:
        """Perform one completion attempt without gateway-level retries."""

    async def complete_stream(
        self, request: LLMRequest, on_delta: DeltaCallback
    ) -> LLMResponse:
        """Compatibility fallback for providers without native streaming."""
        response = await self.complete(request)
        if response.content:
            await on_delta(response.content)
        return response

    async def aclose(self) -> None:
        """Release network resources; default is a no-op."""

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()


__all__ = [
    "TOOL_NAME_PATTERN",
    "MAX_TOOL_SCHEMA_BYTES",
    "MAX_JSON_SCHEMA_BYTES",
    "ToolName",
    "ModelName",
    "MessageRole",
    "ResponseFormat",
    "FinishReason",
    "ToolCall",
    "ToolDefinition",
    "ChatMessage",
    "LLMRequest",
    "LLMResponse",
    "DeltaCallback",
    "map_finish_reason",
    "parse_retry_after",
    "classify_http_status",
    "ChatProvider",
]
