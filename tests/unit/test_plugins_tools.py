"""Tests for plugin loading, tool policy/execution and the worker tool loop."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from ant_nest.config import Settings
from ant_nest.core import NestEngine
from ant_nest.errors import OutputParseError, PluginError, PolicyDeniedError
from ant_nest.plugins import PluginManager
from ant_nest.providers import (
    FinishReason,
    GatewayContext,
    LLMRequest,
    LLMResponse,
    ToolCall,
)
from ant_nest.providers.router import ModelRouter
from ant_nest.schemas import (
    Artifact,
    Goal,
    GoalCreate,
    GoalStatus,
    PlanDraft,
    Task,
    TaskRun,
    TaskSpec,
    TokenUsage,
    ValidationResult,
    WorkerOutput,
    new_goal_id,
    new_run_id,
    new_task_id,
    utc_now,
)
from ant_nest.storage import Database
from ant_nest.workers import WorkerExecutor
from ant_nest.workers.executor import WORKER_OUTPUT_SCHEMA

ROOT = Path(__file__).resolve().parents[2]

_ECHO_SOURCE = '''
from __future__ import annotations
from typing import Any
from ant_nest.plugins import PluginAPI, ToolContext
from ant_nest.schemas import PluginCapability, PluginManifest, ToolRisk, ToolSpec

manifest = PluginManifest(id="__PLUGIN_ID__", name="Echo Plugin", version="1.0.0", capabilities=[PluginCapability.TOOL])

async def echo(arguments: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    return {"echo": arguments.get("text", ""), "goal_id": context.goal_id}

def register(api: PluginAPI) -> None:
    api.register_tool(
        ToolSpec(
            name="__TOOL_NAME__",
            description="Echo text back",
            parameters_schema={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
                "additionalProperties": False,
            },
            risk=__RISK__,
        ),
        echo,
    )
'''

_RICH_SOURCE = '''
from __future__ import annotations
import asyncio
from typing import Any
from ant_nest.plugins import PluginAPI, ToolContext
from ant_nest.schemas import PluginCapability, PluginManifest, ToolRisk, ToolSpec

manifest = PluginManifest(id="rich_plugin", name="Rich Plugin", version="1.0.0", capabilities=[PluginCapability.TOOL])

async def echo(arguments: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    return {"echo": arguments["text"], "goal_id": context.goal_id}

async def system_tool(arguments: dict[str, Any], context: ToolContext) -> str:
    return "system-result"

async def failing(arguments: dict[str, Any], context: ToolContext) -> str:
    raise ValueError("boom")

async def slow(arguments: dict[str, Any], context: ToolContext) -> str:
    await asyncio.sleep(5)
    return "late"

async def long_tool(arguments: dict[str, Any], context: ToolContext) -> str:
    return "x" * 20000

def _schema(**properties: Any):
    return {"type": "object", "properties": properties, "additionalProperties": False}

def register(api: PluginAPI) -> None:
    api.register_tool(ToolSpec(name="echo", description="echo", parameters_schema={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"], "additionalProperties": False}, risk=ToolRisk.READ_ONLY), echo)
    api.register_tool(ToolSpec(name="system_tool", description="system", parameters_schema=_schema(), risk=ToolRisk.SYSTEM), system_tool)
    api.register_tool(ToolSpec(name="failing", description="failing", parameters_schema=_schema(), risk=ToolRisk.READ_ONLY), failing)
    api.register_tool(ToolSpec(name="slow", description="slow", parameters_schema=_schema(), risk=ToolRisk.READ_ONLY), slow)
    api.register_tool(ToolSpec(name="long_tool", description="long", parameters_schema=_schema(), risk=ToolRisk.READ_ONLY), long_tool)
'''


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    data: dict[str, Any] = {
        "data_dir": tmp_path / "data",
        "max_tasks": 4,
        "max_task_attempts": 2,
        "max_workers": 2,
        "max_local_workers": 1,
        "allow_cloud_workers": False,
        "routing_mode": "local_first",
        "ollama_model_small": "small-model",
        "allowed_tool_risks": ["read_only"],
        "enabled_plugins": [],
        "plugin_dirs": [],
        "tool_max_steps": 2,
        "tool_max_calls_per_run": 4,
        "tool_timeout_seconds": 1.0,
    }
    data.update(overrides)
    return Settings(_env_file=None, **data)


def _echo_source(plugin_id: str = "echo_plugin", tool_name: str = "echo", risk: str = "ToolRisk.READ_ONLY") -> str:
    return (
        _ECHO_SOURCE.replace("__PLUGIN_ID__", plugin_id)
        .replace("__TOOL_NAME__", tool_name)
        .replace("__RISK__", risk)
    )


def _write(directory: Path, filename: str, source: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    path.write_text(source, encoding="utf-8")
    return path


def _manager(tmp_path: Path, source: str, *, plugin_id: str = "echo_plugin", **overrides: Any) -> PluginManager:
    plugin_dir = tmp_path / "plugins"
    _write(plugin_dir, f"{plugin_id}.py", source)
    settings = _settings(tmp_path, enabled_plugins=[plugin_id], plugin_dirs=[plugin_dir], **overrides)
    return PluginManager.from_settings(settings)


# ------------------------------------------------------------------ loading / policy
async def test_loads_only_enabled_plugins_and_exposes_policy_filtered_tools(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugins"
    _write(plugin_dir, "echo_plugin.py", _echo_source())
    _write(plugin_dir, "unused_plugin.py", 'raise RuntimeError("should not be imported")\n')
    settings = _settings(
        tmp_path,
        enabled_plugins=["echo_plugin"],
        plugin_dirs=[plugin_dir],
        tool_max_steps=2,
        tool_max_calls_per_run=4,
    )
    manager = PluginManager.from_settings(settings)
    assert [manifest.id for manifest in manager.loaded_plugins] == ["echo_plugin"]
    assert manager.available_tool_names() == ["echo"]
    assert manager.resolve_requested_tools(["echo"])[0].spec.name == "echo"

    denied_settings = _settings(
        tmp_path,
        enabled_plugins=["echo_plugin"],
        plugin_dirs=[plugin_dir],
        allowed_tool_risks=[],
    )
    denied = PluginManager.from_settings(denied_settings)
    assert denied.available_tool_names() == []
    with pytest.raises(PolicyDeniedError):
        denied.resolve_requested_tools(["echo"])
    context = denied.build_context(
        goal_id=new_goal_id(), task_id=new_task_id(), run_id=new_run_id()
    )
    result = await denied.execute("echo", {"text": "hi"}, context=context)
    assert result.ok is False and result.error_code == "policy_denied"

    disabled_settings = _settings(
        tmp_path,
        enabled_plugins=["echo_plugin"],
        plugin_dirs=[plugin_dir],
        tool_max_steps=0,
    )
    disabled = PluginManager.from_settings(disabled_settings)
    assert disabled.available_tool_names() == []
    with pytest.raises(PolicyDeniedError):
        disabled.resolve_requested_tools(["echo"])


def test_plugin_loader_rejects_invalid_plugins(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugins"; plugin_dir.mkdir(exist_ok=True)
    with pytest.raises(PluginError, match="找不到"):
        PluginManager.from_settings(
            _settings(tmp_path, enabled_plugins=["missing_plugin"], plugin_dirs=[plugin_dir])
        )
    with pytest.raises(PluginError, match="ID 不合法"):
        PluginManager.from_settings(
            _settings(tmp_path, enabled_plugins=["../evil"], plugin_dirs=[plugin_dir])
        )
    with pytest.raises(PluginError):
        PluginManager.from_settings(
            _settings(tmp_path, enabled_plugins=["echo_plugin"], plugin_dirs=[])
        )

    _write(plugin_dir, "nomod.py", "value = 1\n")
    with pytest.raises(PluginError, match="manifest"):
        PluginManager.from_settings(
            _settings(tmp_path, enabled_plugins=["nomod"], plugin_dirs=[plugin_dir])
        )

    _write(plugin_dir, "wrong_name.py", _echo_source(plugin_id="other_plugin"))
    with pytest.raises(PluginError, match="不一致"):
        PluginManager.from_settings(
            _settings(tmp_path, enabled_plugins=["wrong_name"], plugin_dirs=[plugin_dir])
        )

    _write(plugin_dir, "no_register.py", _echo_source(plugin_id="no_register").split("def register")[0])
    with pytest.raises(PluginError, match="register"):
        PluginManager.from_settings(
            _settings(tmp_path, enabled_plugins=["no_register"], plugin_dirs=[plugin_dir])
        )

    _write(plugin_dir, "echo_one.py", _echo_source(plugin_id="echo_one", tool_name="same_name"))
    _write(plugin_dir, "echo_two.py", _echo_source(plugin_id="echo_two", tool_name="same_name"))
    with pytest.raises(PluginError, match="工具名冲突"):
        PluginManager.from_settings(
            _settings(
                tmp_path,
                enabled_plugins=["echo_one", "echo_two"],
                plugin_dirs=[plugin_dir],
            )
        )

    no_capability = _echo_source(plugin_id="no_capability").replace(
        "capabilities=[PluginCapability.TOOL]", "capabilities=[]"
    )
    _write(plugin_dir, "no_capability.py", no_capability)
    with pytest.raises(PluginError, match="未声明 tool"):
        PluginManager.from_settings(
            _settings(tmp_path, enabled_plugins=["no_capability"], plugin_dirs=[plugin_dir])
        )


async def test_tool_execution_validation_policy_errors_timeout_and_truncation(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugins"
    _write(plugin_dir, "rich_plugin.py", _RICH_SOURCE)
    settings = _settings(
        tmp_path,
        enabled_plugins=["rich_plugin"],
        plugin_dirs=[plugin_dir],
        tool_timeout_seconds=0.05,
    )
    manager = PluginManager.from_settings(settings)
    assert manager.available_tool_names() == ["echo", "failing", "long_tool", "slow"]
    context = manager.build_context(
        goal_id=new_goal_id(), task_id=new_task_id(), run_id=new_run_id()
    )

    ok = await manager.execute("echo", {"text": "hi"}, context=context)
    assert ok.ok is True and ok.error_code is None
    assert "hi" in ok.content and context.goal_id in ok.content

    missing = await manager.execute("echo", {}, context=context)
    assert missing.ok is False and missing.error_code == "invalid_arguments"
    assert "缺少必填参数" in missing.content
    bad_type = await manager.execute("echo", {"text": 12}, context=context)
    assert bad_type.ok is False and bad_type.error_code == "invalid_arguments"
    assert "类型" in bad_type.content
    extra = await manager.execute("echo", {"text": "hi", "extra": 1}, context=context)
    assert extra.ok is False and extra.error_code == "invalid_arguments"
    assert "未声明参数" in extra.content

    denied = await manager.execute("system_tool", {}, context=context)
    assert denied.ok is False and denied.error_code == "policy_denied"
    unknown = await manager.execute("does_not_exist", {}, context=context)
    assert unknown.ok is False and unknown.error_code == "unknown_tool"

    failed = await manager.execute("failing", {}, context=context)
    assert failed.ok is False and failed.error_code == "tool_error"
    assert "ValueError: boom" in failed.content

    timed_out = await manager.execute("slow", {}, context=context)
    assert timed_out.ok is False and timed_out.error_code == "timeout"

    long_result = await manager.execute("long_tool", {}, context=context)
    assert long_result.ok is True
    assert len(long_result.content) <= 8000
    assert "已截断" in long_result.content


async def test_example_workspace_reader_plugin_confines_paths(tmp_path: Path) -> None:
    settings = _settings(
        tmp_path,
        enabled_plugins=["workspace_reader"],
        plugin_dirs=[ROOT / "plugins"],
    )
    manager = PluginManager.from_settings(settings)
    assert manager.available_tool_names() == ["read_workspace_file"]
    goal_id = new_goal_id()
    context = manager.build_context(
        goal_id=goal_id, task_id=new_task_id(), run_id=new_run_id()
    )
    workspace = context.workspace_dir
    (workspace / "notes").mkdir(parents=True)
    (workspace / "notes" / "info.txt").write_text("hello workspace", encoding="utf-8")
    secret = settings.data_dir / "secret.txt"
    secret.parent.mkdir(parents=True, exist_ok=True)
    secret.write_text("TOP SECRET", encoding="utf-8")

    ok = await manager.execute("read_workspace_file", {"path": "notes/info.txt"}, context=context)
    assert ok.ok is True
    assert "hello workspace" in ok.content

    traversal = await manager.execute(
        "read_workspace_file", {"path": "../../secret.txt"}, context=context
    )
    assert traversal.ok is False and traversal.error_code == "tool_error"
    assert "TOP SECRET" not in traversal.content
    absolute = await manager.execute(
        "read_workspace_file", {"path": str(secret)}, context=context
    )
    assert absolute.ok is False and absolute.error_code == "tool_error"
    assert "TOP SECRET" not in absolute.content
    missing = await manager.execute(
        "read_workspace_file", {"path": "notes/none.txt"}, context=context
    )
    assert missing.ok is False and missing.error_code == "tool_error"


# ------------------------------------------------------------------ worker tool loop
class RecordingGateway:
    def __init__(self, outcomes: Sequence[Any], provider_name: str = "ollama") -> None:
        self._outcomes = list(outcomes)
        self.provider_name = provider_name
        self.calls: list[tuple[LLMRequest, GatewayContext]] = []

    async def complete(self, request: LLMRequest, *, context: GatewayContext) -> LLMResponse:
        self.calls.append((request, context))
        if not self._outcomes:
            raise AssertionError("RecordingGateway 没有剩余结果")
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    async def aclose(self) -> None:
        return None


def _response(content: str = "", *, tool_calls: Sequence[ToolCall] = (), finish: FinishReason = FinishReason.STOP) -> LLMResponse:
    return LLMResponse(
        provider="ollama",
        model="small-model",
        content=content,
        tool_calls=list(tool_calls),
        finish_reason=finish,
        usage=TokenUsage(input_tokens=5, output_tokens=3),
    )


def _worker_output(summary: str = "done", content: str = "final answer") -> str:
    return json.dumps({"summary": summary, "content": content, "memory_notes": []}, ensure_ascii=False)


def _fixtures(requested_tools: Sequence[str]) -> tuple[Goal, Task, TaskRun]:
    goal = Goal(prompt="工具任务", title="工具任务", constraints=[], acceptance_criteria=["完成"])
    task = Task(
        goal_id=goal.id,
        plan_key="T1",
        title="工具任务",
        description="使用工具后给出结果",
        acceptance_criteria=["完成"],
        requested_tools=list(requested_tools),
    )
    run = TaskRun(task_id=task.id, goal_id=goal.id, attempt_no=1, started_at=utc_now(), heartbeat_at=utc_now())
    return goal, task, run


def _route(settings: Settings, gateway: RecordingGateway):
    router = ModelRouter(
        settings,
        cloud_gateway=None,
        local_gateway=gateway,  # type: ignore[arg-type]
        local_small_model="small-model",
        local_strong_model=None,
    )
    route = router.select(complexity=1, allow_cloud=False, local_busy=0, cloud_busy=0)
    assert route is not None
    return route


async def test_worker_executes_requested_tool_and_feeds_result_back(tmp_path: Path) -> None:
    manager = _manager(tmp_path, _echo_source())
    settings = _settings(
        tmp_path,
        enabled_plugins=["echo_plugin"],
        plugin_dirs=[tmp_path / "plugins"],
        tool_max_steps=2,
        tool_max_calls_per_run=4,
    )
    goal, task, run = _fixtures(["echo"])
    gateway = RecordingGateway([
        _response(
            tool_calls=[ToolCall(id="call_1", name="echo", arguments={"text": "hello"})],
            finish=FinishReason.TOOL_CALLS,
        ),
        _response(_worker_output("done", "final answer")),
    ])
    executor = WorkerExecutor(settings, plugin_manager=manager)

    output = await executor.execute(goal=goal, task=task, run=run, route=_route(settings, gateway))

    assert output.content == "final answer"
    assert len(gateway.calls) == 2
    first, second = gateway.calls[0][0], gateway.calls[1][0]
    assert [tool.name for tool in first.tools] == ["echo"]
    assert first.tool_choice == "auto"
    assert first.response_format.value == "json_object"
    assert first.json_schema == WORKER_OUTPUT_SCHEMA
    assert "本次只可使用这些工具：echo" in (first.messages[0].content or "")
    assert [tool.name for tool in second.tools] == ["echo"]
    assert len(second.messages) == 4
    assert second.messages[2].role.value == "assistant"
    assert second.messages[2].tool_calls[0].id == "call_1"
    assert second.messages[3].role.value == "tool"
    assert second.messages[3].tool_call_id == "call_1"
    assert "hello" in (second.messages[3].content or "")


async def test_worker_tool_limits_end_tool_phase_and_deny_extra_calls(tmp_path: Path) -> None:
    manager = _manager(tmp_path, _echo_source())
    settings = _settings(
        tmp_path,
        enabled_plugins=["echo_plugin"],
        plugin_dirs=[tmp_path / "plugins"],
        tool_max_steps=1,
        tool_max_calls_per_run=1,
    )
    goal, task, run = _fixtures(["echo"])
    gateway = RecordingGateway([
        _response(
            tool_calls=[
                ToolCall(id="call_1", name="echo", arguments={"text": "first"}),
                ToolCall(id="call_2", name="echo", arguments={"text": "second"}),
            ],
            finish=FinishReason.TOOL_CALLS,
        ),
        _response(_worker_output("done", "limited final")),
    ])
    executor = WorkerExecutor(settings, plugin_manager=manager)

    output = await executor.execute(goal=goal, task=task, run=run, route=_route(settings, gateway))

    assert output.content == "limited final"
    assert len(gateway.calls) == 2
    second_request = gateway.calls[1][0]
    assert second_request.tools == [] and second_request.tool_choice is None
    tool_messages = [m for m in second_request.messages if m.role.value == "tool"]
    assert len(tool_messages) == 2
    assert any("first" in (m.content or "") for m in tool_messages)
    assert any("tool_call_budget_exceeded" in (m.content or "") for m in tool_messages)
    assert any(m.tool_call_id == "call_2" and "tool_call_budget_exceeded" in (m.content or "") for m in tool_messages)


async def test_worker_only_executes_task_requested_tools(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugins"
    _write(plugin_dir, "rich_plugin.py", _RICH_SOURCE)
    settings = _settings(
        tmp_path,
        enabled_plugins=["rich_plugin"],
        plugin_dirs=[plugin_dir],
        allowed_tool_risks=["read_only"],
    )
    manager = PluginManager.from_settings(settings)
    goal, task, run = _fixtures(["echo"])
    gateway = RecordingGateway([
        _response(
            tool_calls=[ToolCall(id="call_1", name="failing", arguments={})],
            finish=FinishReason.TOOL_CALLS,
        ),
        _response(_worker_output("done", "ok final")),
    ])
    executor = WorkerExecutor(settings, plugin_manager=manager)

    output = await executor.execute(goal=goal, task=task, run=run, route=_route(settings, gateway))

    assert output.content == "ok final"
    tool_messages = [m for m in gateway.calls[1][0].messages if m.role.value == "tool"]
    assert len(tool_messages) == 1
    assert "tool_not_allowed" in (tool_messages[0].content or "")
    assert "ValueError: boom" not in (tool_messages[0].content or "")


async def test_worker_rejects_tool_calls_after_tools_disabled(tmp_path: Path) -> None:
    manager = _manager(tmp_path, _echo_source())
    settings = _settings(
        tmp_path,
        enabled_plugins=["echo_plugin"],
        plugin_dirs=[tmp_path / "plugins"],
        tool_max_steps=1,
        tool_max_calls_per_run=4,
    )
    goal, task, run = _fixtures(["echo"])
    gateway = RecordingGateway([
        _response(
            tool_calls=[ToolCall(id="call_1", name="echo", arguments={"text": "first"})],
            finish=FinishReason.TOOL_CALLS,
        ),
        _response(
            tool_calls=[ToolCall(id="call_2", name="echo", arguments={"text": "second"})],
            finish=FinishReason.TOOL_CALLS,
        ),
    ])
    executor = WorkerExecutor(settings, plugin_manager=manager)
    with pytest.raises(OutputParseError, match="工具不可用后仍请求工具"):
        await executor.execute(goal=goal, task=task, run=run, route=_route(settings, gateway))
    assert len(gateway.calls) == 2
    assert gateway.calls[1][0].tools == []


class ToolAwareQueen:
    def __init__(self) -> None:
        self.available_tools: tuple[str, ...] | None = None
        self.plan_draft = PlanDraft(
            summary="工具计划",
            tasks=[
                TaskSpec(
                    key="T1",
                    title="工具任务",
                    description="使用工具后给出结果",
                    acceptance_criteria=["完成"],
                    requested_tools=["echo"],
                    complexity=1,
                )
            ],
        )

    async def plan(self, goal: Goal, *, available_tools: Sequence[str] = ()) -> PlanDraft:
        self.available_tools = tuple(available_tools)
        return self.plan_draft

    async def review(
        self, goal: Goal, task: Task, artifact: Artifact, *, upstream_context: str = ""
    ) -> ValidationResult:
        return ValidationResult(approved=True, score=95, feedback="通过")

    async def synthesize(
        self, goal: Goal, tasks: Sequence[Task], artifacts: Sequence[Artifact]
    ) -> str:
        return "# 最终交付物\n\n" + "\n\n".join(artifact.content for artifact in artifacts)


async def test_engine_passes_available_tools_to_queen_and_runs_tool_loop(tmp_path: Path) -> None:
    manager = _manager(tmp_path, _echo_source())
    settings = _settings(
        tmp_path,
        enabled_plugins=["echo_plugin"],
        plugin_dirs=[tmp_path / "plugins"],
        scheduler_tick_seconds=0.05,
    )
    db = Database(":memory:")
    await db.initialize()
    gateway = RecordingGateway([
        _response(
            tool_calls=[ToolCall(id="call_1", name="echo", arguments={"text": "integrated"})],
            finish=FinishReason.TOOL_CALLS,
        ),
        _response(_worker_output("done", "integrated final")),
    ])
    router = ModelRouter(
        settings,
        cloud_gateway=None,
        local_gateway=gateway,  # type: ignore[arg-type]
        local_small_model="small-model",
        local_strong_model=None,
    )
    queen = ToolAwareQueen()
    engine = NestEngine(
        settings=settings,
        db=db,
        queen=queen,  # type: ignore[arg-type]
        worker_executor=WorkerExecutor(settings, plugin_manager=manager),
        router=router,  # type: ignore[arg-type]
        plugin_manager=manager,
    )
    try:
        result = await engine.run_goal(
            GoalCreate(prompt="集成工具", title="集成工具", allow_cloud_workers=False)
        )
        assert result.goal.status is GoalStatus.COMPLETED
        assert queen.available_tools == ("echo",)
        assert len(gateway.calls) == 2
        tool_messages = [m for m in gateway.calls[1][0].messages if m.role.value == "tool"]
        assert tool_messages
        assert "integrated" in (tool_messages[0].content or "")
        assert result.final_path is not None
    finally:
        await db.close()


async def test_worker_denies_disallowed_or_missing_requested_tools_before_model_call(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugins"
    _write(plugin_dir, "rich_plugin.py", _RICH_SOURCE)
    settings = _settings(
        tmp_path,
        enabled_plugins=["rich_plugin"],
        plugin_dirs=[plugin_dir],
        allowed_tool_risks=["read_only"],
    )
    manager = PluginManager.from_settings(settings)
    gateway = RecordingGateway([])
    executor = WorkerExecutor(settings, plugin_manager=manager)
    for requested in (["system_tool"], ["missing_tool"]):
        goal, task, run = _fixtures(requested)
        with pytest.raises(PolicyDeniedError):
            await executor.execute(goal=goal, task=task, run=run, route=_route(settings, gateway))
    assert gateway.calls == []
