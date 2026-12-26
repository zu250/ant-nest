"""Plugin author-facing API for registering tools and artifact validators."""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import Field, ValidationError

from ant_nest.config import Settings
from ant_nest.errors import PluginError
from ant_nest.providers.base import ChatProvider
from ant_nest.schemas import (
    Artifact,
    Goal,
    PluginCapability,
    PluginManifest,
    Task,
    ToolSpec,
    ValidationResult,
)
from ant_nest.schemas.common import AntModel, Identifier

_VALIDATOR_NAME_PATTERN = r"^[A-Za-z][A-Za-z0-9_.-]{0,127}$"
_PROVIDER_NAME_PATTERN = r"^[a-z][a-z0-9_-]{1,63}$"
_RESERVED_PROVIDER_NAMES = frozenset({"deepseek", "ollama"})


class ToolContext(AntModel):
    """Execution context passed to tool handlers; contains no secrets."""

    goal_id: Identifier
    task_id: Identifier | None = None
    run_id: Identifier | None = None
    workspace_dir: Path


class ToolExecutionResult(AntModel):
    """Normalized result of one tool invocation, safe to send back to a model."""

    tool_name: str = Field(min_length=1, max_length=64)
    ok: bool
    content: str = Field(min_length=1, max_length=12_000)
    error_code: str | None = Field(default=None, max_length=64)


ToolHandler = Callable[[dict[str, Any], ToolContext], Awaitable[Any] | Any]


class ValidationContext(AntModel):
    """Context passed to validator handlers; contains no secrets."""

    goal: Goal
    task: Task
    artifact: Artifact
    workspace_dir: Path


ValidatorHandler = Callable[[ValidationContext], Awaitable[ValidationResult] | ValidationResult]
ProviderFactory = Callable[[Settings], ChatProvider]


@dataclass(frozen=True, slots=True)
class PluginTool:
    """A registered tool: owning plugin id, public spec and implementation."""

    plugin_id: str
    spec: ToolSpec
    handler: ToolHandler


@dataclass(frozen=True, slots=True)
class PluginValidator:
    """A registered validator: owning plugin id, unique name and handler."""

    plugin_id: str
    name: str
    handler: ValidatorHandler


@dataclass(frozen=True, slots=True)
class PluginProvider:
    """A registered provider factory: owning plugin id, name and ChatProvider factory."""

    plugin_id: str
    name: str
    factory: ProviderFactory


class PluginAPI:
    """API object passed to each plugin's synchronous ``register(api)`` function."""

    def __init__(
        self,
        manifest: PluginManifest,
        register_tool: Callable[[PluginTool], None],
        register_validator: Callable[[PluginValidator], None] | None = None,
        register_provider: Callable[[PluginProvider], None] | None = None,
    ) -> None:
        self._manifest = manifest
        self._register_tool = register_tool
        self._register_validator = register_validator
        self._register_provider = register_provider

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    def register_tool(self, spec: ToolSpec, handler: ToolHandler) -> None:
        """Register one tool. The plugin manifest must declare the ``tool`` capability."""
        if PluginCapability.TOOL not in self._manifest.capabilities:
            raise PluginError(
                f"插件 {self._manifest.id} 的 manifest.capabilities 未声明 tool，不能注册工具"
            )
        if isinstance(spec, dict):
            try:
                spec = ToolSpec.model_validate(spec)
            except ValidationError as exc:
                raise PluginError(
                    f"插件 {self._manifest.id} 的工具声明不合法：{exc}"
                ) from exc
        if not isinstance(spec, ToolSpec):
            raise PluginError(f"插件 {self._manifest.id} 的工具声明必须是 ToolSpec")
        if not callable(handler):
            raise PluginError(f"插件 {self._manifest.id} 的工具 {spec.name} handler 不可调用")
        self._register_tool(PluginTool(plugin_id=self._manifest.id, spec=spec, handler=handler))

    def register_validator(self, name: str, handler: ValidatorHandler) -> None:
        """Register one artifact validator. The manifest must declare ``validator``."""
        if PluginCapability.VALIDATOR not in self._manifest.capabilities:
            raise PluginError(
                f"插件 {self._manifest.id} 的 manifest.capabilities 未声明 validator，不能注册校验器"
            )
        if self._register_validator is None:
            raise PluginError("当前插件加载器不支持校验器注册")
        if not isinstance(name, str):
            raise PluginError(f"插件 {self._manifest.id} 的校验器名称必须是字符串")
        clean = name.strip()
        if re.fullmatch(_VALIDATOR_NAME_PATTERN, clean) is None:
            raise PluginError(
                f"插件 {self._manifest.id} 的校验器名称不合法：{name!r}"
                "（需匹配字母开头的字母数字/下划线/点/连字符，最多 128 字符）"
            )
        if not callable(handler):
            raise PluginError(f"插件 {self._manifest.id} 的校验器 {clean} handler 不可调用")
        self._register_validator(
            PluginValidator(plugin_id=self._manifest.id, name=clean, handler=handler)
        )

    def register_provider(self, name: str, factory: ProviderFactory) -> None:
        """Register a ChatProvider factory. The manifest must declare ``provider``."""
        if PluginCapability.PROVIDER not in self._manifest.capabilities:
            raise PluginError(
                f"插件 {self._manifest.id} 的 manifest.capabilities 未声明 provider，不能注册 Provider"
            )
        if self._register_provider is None:
            raise PluginError("当前插件加载器不支持 Provider 注册")
        if not isinstance(name, str):
            raise PluginError(f"插件 {self._manifest.id} 的 Provider 名称必须是字符串")
        clean = name.strip()
        if re.fullmatch(_PROVIDER_NAME_PATTERN, clean) is None:
            raise PluginError(
                f"插件 {self._manifest.id} 的 Provider 名称不合法：{name!r}"
                "（需匹配 ^[a-z][a-z0-9_-]{1,63}$）"
            )
        if clean in _RESERVED_PROVIDER_NAMES:
            raise PluginError(f"Provider 名称 {clean!r} 是内置 Provider，不能被插件覆盖")
        if not callable(factory):
            raise PluginError(f"插件 {self._manifest.id} 的 Provider {clean} factory 不可调用")
        self._register_provider(
            PluginProvider(plugin_id=self._manifest.id, name=clean, factory=factory)
        )


__all__ = [
    "ToolContext",
    "ToolExecutionResult",
    "ToolHandler",
    "ValidationContext",
    "ValidatorHandler",
    "ProviderFactory",
    "PluginTool",
    "PluginValidator",
    "PluginProvider",
    "PluginAPI",
]
