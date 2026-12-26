"""Explicit plugin discovery/loading, policy filtering, bounded tool execution
and fail-closed validator plugin execution.

Only plugin ids listed in ``settings.enabled_plugins`` are loaded, and only from
files named ``<plugin_id>.py`` (or ``<plugin_id>/__init__.py``) inside the
configured ``settings.plugin_dirs``. Loading executes trusted plugin code, so
enabling a plugin is an explicit trust decision. Tools whose risk level is not
in ``settings.allowed_tool_risks`` are neither advertised to models nor
executable.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import inspect
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ant_nest.config import Settings
from ant_nest.errors import PluginError, PolicyDeniedError
from ant_nest.logging_setup import get_logger
from ant_nest.plugins.api import (
    PluginAPI,
    PluginProvider,
    PluginTool,
    PluginValidator,
    ToolContext,
    ToolExecutionResult,
    ValidationContext,
)
from ant_nest.providers.base import ChatProvider
from ant_nest.schemas import PluginManifest, ValidationIssue, ValidationResult
from ant_nest.schemas.plugin import PLUGIN_ID_PATTERN

MAX_TOOL_RESULT_CHARS = 8000
_TRUNCATION_NOTE = "\n...(工具输出过长，已截断)"


def _truncate(text: str, limit: int = MAX_TOOL_RESULT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - len(_TRUNCATION_NOTE)] + _TRUNCATION_NOTE


def _json_type_ok(value: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "null":
        return value is None
    return True


def _validate_arguments(schema: dict[str, Any], arguments: dict[str, Any]) -> tuple[bool, str]:
    required = schema.get("required", [])
    if isinstance(required, list):
        missing = [name for name in required if isinstance(name, str) and name not in arguments]
        if missing:
            return False, f"缺少必填参数：{', '.join(missing)}"
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        properties = {}
    if schema.get("additionalProperties") is False:
        extra = sorted(key for key in arguments if key not in properties)
        if extra:
            return False, f"包含未声明参数：{', '.join(extra)}"
    for key, value in arguments.items():
        prop = properties.get(key)
        if isinstance(prop, dict):
            expected = prop.get("type")
            if isinstance(expected, str) and not _json_type_ok(value, expected):
                return False, f"参数 {key} 的类型应为 {expected}"
    return True, ""


def _serialize_result(raw: Any) -> str:
    if isinstance(raw, str):
        text = raw
    elif hasattr(raw, "model_dump"):
        try:
            text = json.dumps(raw.model_dump(mode="json"), ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = str(raw)
    else:
        try:
            text = json.dumps(raw, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = str(raw)
    if not text.strip():
        text = "(工具未返回内容)"
    return _truncate(text)


class PluginManager:
    """Loads enabled plugins and exposes policy-filtered tools."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._tools: dict[str, PluginTool] = {}
        self._validators: dict[str, PluginValidator] = {}
        self._providers: dict[str, PluginProvider] = {}
        self._plugins: dict[str, PluginManifest] = {}
        self._logger = get_logger("plugins")

    @classmethod
    def from_settings(cls, settings: Settings) -> "PluginManager":
        manager = cls(settings)
        manager.load()
        return manager

    @property
    def loaded_plugins(self) -> list[PluginManifest]:
        return list(self._plugins.values())

    @property
    def validators(self) -> list[PluginValidator]:
        return list(self._validators.values())

    @property
    def providers(self) -> list[PluginProvider]:
        return list(self._providers.values())

    def create_provider(self, name: str, settings: Settings) -> ChatProvider:
        """Instantiate a registered provider plugin and validate its identity."""
        registered = self._providers.get(name)
        if registered is None:
            available = ", ".join(sorted(self._providers)) or "（无）"
            raise PluginError(
                f"未知的 Provider 插件：{name!r}（已加载的 Provider 插件：{available}）"
            )
        try:
            instance = registered.factory(settings)
        except Exception as exc:  # noqa: BLE001
            raise PluginError(
                f"Provider 插件 {registered.plugin_id} 创建 {name!r} 失败："
                f"{type(exc).__name__}: {exc}"
            ) from exc
        if inspect.isawaitable(instance):
            close = getattr(instance, "close", None)
            if callable(close):
                close()
            raise PluginError(f"Provider 插件 {registered.plugin_id} 的 factory 必须是同步函数")
        if not isinstance(instance, ChatProvider):
            raise PluginError(
                f"Provider 插件 {registered.plugin_id} 的 factory 必须返回 ChatProvider 实例"
            )
        if instance.name != name:
            raise PluginError(
                f"Provider 插件 {registered.plugin_id} 返回的 ChatProvider.name={instance.name!r} "
                f"与注册名 {name!r} 不一致"
            )
        self._logger.info(
            "provider.created",
            extra={"event": "provider.created", "provider": name,
                   "plugin_id": registered.plugin_id},
        )
        return instance

    @property
    def tools_enabled(self) -> bool:
        return (
            self._settings.tool_max_steps > 0
            and self._settings.tool_max_calls_per_run > 0
        )

    def get_tool(self, name: str) -> PluginTool | None:
        return self._tools.get(name)

    def _allowed_tools(self) -> list[PluginTool]:
        if not self.tools_enabled:
            return []
        allowed_risks = set(self._settings.allowed_tool_risks)
        return [
            self._tools[name]
            for name in sorted(self._tools)
            if self._tools[name].spec.risk in allowed_risks
        ]

    def available_tool_names(self) -> list[str]:
        """Names of tools that may be offered to models under the current policy."""
        return [tool.spec.name for tool in self._allowed_tools()]

    def resolve_requested_tools(self, names: Sequence[str]) -> list[PluginTool]:
        """Resolve task-requested tools or raise ``PolicyDeniedError``.

        Every requested tool must exist and have an allowed risk level. The
        returned order follows the task's request order.
        """
        if not names:
            return []
        if not self.tools_enabled:
            raise PolicyDeniedError(
                "工具调用已被配置禁用（tool_max_steps 或 tool_max_calls_per_run 为 0）"
            )
        allowed_risks = set(self._settings.allowed_tool_risks)
        resolved: list[PluginTool] = []
        denied: list[str] = []
        for name in names:
            tool = self._tools.get(name)
            if tool is None:
                denied.append(f"{name}（未找到）")
            elif tool.spec.risk not in allowed_risks:
                denied.append(f"{name}（风险 {tool.spec.risk.value} 未授权）")
            else:
                resolved.append(tool)
        if denied:
            raise PolicyDeniedError(
                "任务请求的工具不可用或未授权：" + ", ".join(dict.fromkeys(denied))
            )
        return resolved

    def build_context(
        self,
        *,
        goal_id: str,
        task_id: str | None = None,
        run_id: str | None = None,
    ) -> ToolContext:
        return ToolContext(
            goal_id=goal_id,
            task_id=task_id,
            run_id=run_id,
            workspace_dir=self._settings.workspaces_dir / goal_id,
        )

    def build_validation_context(
        self, *, goal: Any, task: Any, artifact: Any
    ) -> ValidationContext:
        return ValidationContext(
            goal=goal,
            task=task,
            artifact=artifact,
            workspace_dir=self._settings.workspaces_dir / goal.id,
        )

    async def run_validators(
        self, *, goal: Any, task: Any, artifact: Any
    ) -> list[tuple[str, ValidationResult]]:
        """Run enabled validator plugins in order, stopping after first rejection."""
        if not self._validators:
            return []
        context = self.build_validation_context(goal=goal, task=task, artifact=artifact)
        results: list[tuple[str, ValidationResult]] = []
        for validator in list(self._validators.values()):
            try:
                if inspect.iscoroutinefunction(validator.handler):
                    raw = await asyncio.wait_for(
                        validator.handler(context),
                        timeout=self._settings.validator_timeout_seconds,
                    )
                else:
                    raw = await asyncio.wait_for(
                        asyncio.to_thread(validator.handler, context),
                        timeout=self._settings.validator_timeout_seconds,
                    )
                    if inspect.isawaitable(raw):
                        raw = await asyncio.wait_for(
                            raw, timeout=self._settings.validator_timeout_seconds
                        )
                result = self._coerce_validation_result(raw, validator.name)
            except asyncio.TimeoutError:
                self._logger.warning(
                    "validator.timeout",
                    extra={"event": "validator.timeout", "validator": validator.name,
                           "plugin_id": validator.plugin_id},
                )
                result = self._validator_error(
                    f"校验器 {validator.name} 执行超时（{self._settings.validator_timeout_seconds} 秒）"
                )
            except Exception as exc:  # noqa: BLE001 - fail closed
                self._logger.warning(
                    "validator.failed",
                    extra={"event": "validator.failed", "validator": validator.name,
                           "plugin_id": validator.plugin_id, "error_type": type(exc).__name__},
                )
                result = self._validator_error(
                    f"校验器 {validator.name} 异常：{type(exc).__name__}: {exc}"
                )
            results.append((validator.name, result))
            if not result.approved:
                break
        return results

    @staticmethod
    def _coerce_validation_result(raw: Any, validator_name: str) -> ValidationResult:
        if isinstance(raw, ValidationResult):
            return raw
        if isinstance(raw, dict):
            try:
                return ValidationResult.model_validate(raw)
            except ValidationError as exc:
                return PluginManager._validator_error(
                    f"校验器 {validator_name} 返回结果不符合契约：{exc}"
                )
        return PluginManager._validator_error(
            f"校验器 {validator_name} 必须返回 ValidationResult 或等价对象"
        )

    @staticmethod
    def _validator_error(message: str) -> ValidationResult:
        text = message.strip()[:2000] or "插件校验器执行失败"
        return ValidationResult(
            approved=False,
            score=0,
            issues=[ValidationIssue(code="validator_error", message=text[:500])],
            feedback=text,
        )

    async def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        context: ToolContext,
    ) -> ToolExecutionResult:
        tool = self._tools.get(tool_name)
        if tool is None:
            return self._error(tool_name, "unknown_tool", f"未知工具：{tool_name}")
        allowed_risks = set(self._settings.allowed_tool_risks)
        if tool.spec.risk not in allowed_risks:
            self._logger.warning(
                "tool.policy_denied",
                extra={
                    "event": "tool.policy_denied",
                    "tool_name": tool_name,
                    "plugin_id": tool.plugin_id,
                    "risk": tool.spec.risk.value,
                },
            )
            return self._error(
                tool_name,
                "policy_denied",
                f"工具 {tool_name} 的风险等级 {tool.spec.risk.value} 未被授权",
            )
        ok, message = _validate_arguments(tool.spec.parameters_schema, arguments)
        if not ok:
            return self._error(tool_name, "invalid_arguments", message)
        try:
            if inspect.iscoroutinefunction(tool.handler):
                raw = await asyncio.wait_for(
                    tool.handler(arguments, context),
                    timeout=self._settings.tool_timeout_seconds,
                )
            else:
                raw = await asyncio.wait_for(
                    asyncio.to_thread(tool.handler, arguments, context),
                    timeout=self._settings.tool_timeout_seconds,
                )
                if inspect.isawaitable(raw):
                    raw = await asyncio.wait_for(raw, timeout=self._settings.tool_timeout_seconds)
        except asyncio.TimeoutError:
            return self._error(
                tool_name,
                "timeout",
                f"工具执行超时（{self._settings.tool_timeout_seconds} 秒）",
            )
        except PolicyDeniedError as exc:
            return self._error(tool_name, "policy_denied", str(exc))
        except Exception as exc:  # noqa: BLE001 - report as tool error to model
            self._logger.warning(
                "tool.failed",
                extra={
                    "event": "tool.failed",
                    "tool_name": tool_name,
                    "plugin_id": tool.plugin_id,
                    "error_type": type(exc).__name__,
                },
            )
            return self._error(tool_name, "tool_error", f"{type(exc).__name__}: {exc}")
        return ToolExecutionResult(tool_name=tool_name, ok=True, content=_serialize_result(raw))

    def _error(self, tool_name: str, error_code: str, message: str) -> ToolExecutionResult:
        content = json.dumps(
            {"ok": False, "error": error_code, "message": message[:2000]},
            ensure_ascii=False,
        )
        return ToolExecutionResult(
            tool_name=tool_name,
            ok=False,
            content=_truncate(content),
            error_code=error_code,
        )

    # ------------------------------------------------------------------ loading
    def load(self) -> None:
        enabled = list(self._settings.enabled_plugins)
        if not enabled:
            return
        if not self._settings.plugin_dirs:
            raise PluginError("已启用插件但未配置 plugin_dirs")
        directories = [Path(directory) for directory in self._settings.plugin_dirs]
        for plugin_id in enabled:
            if re.fullmatch(PLUGIN_ID_PATTERN, plugin_id) is None:
                raise PluginError(f"插件 ID 不合法：{plugin_id!r}")
            path = self._find_plugin_file(plugin_id, directories)
            self._load_one(plugin_id, path)

    @staticmethod
    def _find_plugin_file(plugin_id: str, directories: Sequence[Path]) -> Path:
        for directory in directories:
            candidate = directory / f"{plugin_id}.py"
            if candidate.is_file():
                return candidate
            package = directory / plugin_id / "__init__.py"
            if package.is_file():
                return package
        searched = ", ".join(str(directory) for directory in directories)
        raise PluginError(f"找不到已启用插件 {plugin_id}（搜索目录：{searched}）")

    def _load_one(self, plugin_id: str, path: Path) -> None:
        digest = hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:12]
        module_name = f"ant_nest_plugin_{plugin_id}_{digest}"
        try:
            spec = importlib.util.spec_from_file_location(module_name, path)
            if spec is None or spec.loader is None:
                raise PluginError(f"无法为插件创建加载器：{path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
        except PluginError:
            sys.modules.pop(module_name, None)
            raise
        except Exception as exc:  # noqa: BLE001
            sys.modules.pop(module_name, None)
            raise PluginError(
                f"加载插件 {plugin_id} 失败（{path}）：{type(exc).__name__}: {exc}"
            ) from exc

        manifest_obj = getattr(module, "manifest", None)
        if isinstance(manifest_obj, dict):
            try:
                manifest = PluginManifest.model_validate(manifest_obj)
            except ValidationError as exc:
                raise PluginError(f"插件 {plugin_id} 的 manifest 不合法：{exc}") from exc
        elif isinstance(manifest_obj, PluginManifest):
            manifest = manifest_obj
        else:
            raise PluginError(f"插件 {plugin_id} 必须导出 PluginManifest 类型的 manifest")
        if manifest.id != plugin_id:
            raise PluginError(
                f"插件文件 {path} 的 manifest.id={manifest.id!r} 与启用的插件 ID {plugin_id!r} 不一致"
            )
        register = getattr(module, "register", None)
        if not callable(register):
            raise PluginError(f"插件 {plugin_id} 必须导出同步函数 register(api)")

        pending: dict[str, PluginTool] = {}
        pending_validators: dict[str, PluginValidator] = {}
        pending_providers: dict[str, PluginProvider] = {}

        def add_tool(tool: PluginTool) -> None:
            existing = self._tools.get(tool.spec.name) or pending.get(tool.spec.name)
            if existing is not None:
                raise PluginError(
                    f"工具名冲突：{tool.spec.name} 已被插件 {existing.plugin_id} 注册"
                )
            pending[tool.spec.name] = tool

        def add_validator(validator: PluginValidator) -> None:
            existing = self._validators.get(validator.name) or pending_validators.get(validator.name)
            if existing is not None:
                raise PluginError(
                    f"校验器名称冲突：{validator.name} 已被插件 {existing.plugin_id} 注册"
                )
            pending_validators[validator.name] = validator

        def add_provider(provider: PluginProvider) -> None:
            existing = self._providers.get(provider.name) or pending_providers.get(provider.name)
            if existing is not None:
                raise PluginError(
                    f"Provider 名称冲突：{provider.name} 已被插件 {existing.plugin_id} 注册"
                )
            pending_providers[provider.name] = provider

        api = PluginAPI(manifest, add_tool, add_validator, add_provider)
        try:
            result = register(api)
        except PluginError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise PluginError(
                f"插件 {plugin_id} 注册失败：{type(exc).__name__}: {exc}"
            ) from exc
        if inspect.isawaitable(result):
            close = getattr(result, "close", None)
            if callable(close):
                close()
            raise PluginError(f"插件 {plugin_id} 的 register 必须是同步函数")
        self._tools.update(pending)
        self._validators.update(pending_validators)
        self._providers.update(pending_providers)
        self._plugins[plugin_id] = manifest
        self._logger.info(
            "plugin.loaded",
            extra={
                "event": "plugin.loaded",
                "plugin_id": plugin_id,
                "plugin_version": manifest.version,
                "tools": sorted(pending),
                "validators": sorted(pending_validators),
                "providers": sorted(pending_providers),
            },
        )


__all__ = ["MAX_TOOL_RESULT_CHARS", "PluginManager"]
