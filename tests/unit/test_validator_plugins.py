"""Tests for validator plugins, fail-closed behavior and engine integration."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from ant_nest.config import Settings
from ant_nest.core import NestEngine
from ant_nest.errors import PluginError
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
    ArtifactKind,
    ArtifactStatus,
    Goal,
    GoalCreate,
    GoalStatus,
    PlanDraft,
    Task,
    TaskRun,
    TaskSpec,
    TokenUsage,
    ValidationResult,
    ValidatorKind,
    new_run_id,
    utc_now,
)
from ant_nest.storage import (
    Database,
    TaskRepository,
    ValidationRepository,
)
from ant_nest.workers import WorkerExecutor

ROOT = Path(__file__).resolve().parents[2]

_PLUGIN_HEADER = '''from __future__ import annotations
import asyncio
from ant_nest.plugins import PluginAPI, ValidationContext
from ant_nest.schemas import PluginCapability, PluginManifest, ValidationIssue, ValidationResult

manifest = PluginManifest(id="__PLUGIN_ID__", name="Validator Plugin", version="1.0.0", capabilities=__CAPS__)
'''

_REJECT_BAD_BODY = '''
def no_bad_words(context: ValidationContext) -> ValidationResult:
    if "BAD" in context.artifact.content:
        return ValidationResult(approved=False, score=10, issues=[ValidationIssue(code="bad_word", message="content contains BAD")], feedback="please remove BAD")
    return ValidationResult(approved=True, score=90, feedback="ok")

def register(api: PluginAPI) -> None:
    api.register_validator("no_bad_words", no_bad_words)
'''


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    data: dict[str, Any] = {
        "data_dir": tmp_path / "data",
        "max_tasks": 4,
        "max_task_attempts": 3,
        "max_workers": 2,
        "max_local_workers": 1,
        "allow_cloud_workers": False,
        "routing_mode": "local_first",
        "ollama_model_small": "small-model",
        "enabled_plugins": [],
        "plugin_dirs": [],
        "tool_max_steps": 2,
        "tool_max_calls_per_run": 4,
        "tool_timeout_seconds": 1.0,
        "validator_timeout_seconds": 1.0,
        "scheduler_tick_seconds": 0.05,
    }
    data.update(overrides)
    return Settings(_env_file=None, **data)


def _write_plugin(
    directory: Path,
    plugin_id: str,
    body: str,
    *,
    capabilities: str = "[PluginCapability.VALIDATOR]",
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    source = (
        _PLUGIN_HEADER.replace("__PLUGIN_ID__", plugin_id).replace("__CAPS__", capabilities)
        + "\n"
        + body
    )
    path = directory / f"{plugin_id}.py"
    path.write_text(source, encoding="utf-8")
    return path


def _manager(tmp_path: Path, plugin_id: str, body: str, **overrides: Any) -> PluginManager:
    plugin_dir = tmp_path / "plugins"
    _write_plugin(plugin_dir, plugin_id, body)
    settings = _settings(
        tmp_path, enabled_plugins=[plugin_id], plugin_dirs=[plugin_dir], **overrides
    )
    return PluginManager.from_settings(settings)


def _validation_inputs(content: str = "artifact content"):
    goal = Goal(prompt="校验目标", title="校验目标", constraints=[], acceptance_criteria=["完成"])
    task = Task(
        goal_id=goal.id,
        plan_key="T1",
        title="校验任务",
        description="生成内容",
        acceptance_criteria=["完成"],
    )
    artifact = Artifact(
        goal_id=goal.id,
        task_id=task.id,
        run_id=new_run_id(),
        kind=ArtifactKind.TASK_OUTPUT,
        title="输出",
        status=ArtifactStatus.DRAFT,
        content=content,
    )
    return goal, task, artifact


async def test_validator_plugins_run_in_order_and_stop_after_rejection(tmp_path: Path) -> None:
    body = '''
def check_approve(context: ValidationContext) -> ValidationResult:
    return ValidationResult(approved=True, score=90, feedback="first ok")

def check_reject(context: ValidationContext) -> ValidationResult:
    return ValidationResult(approved=False, score=20, issues=[ValidationIssue(code="rejected_second", message="second rejects")], feedback="fix second")

def check_never(context: ValidationContext) -> ValidationResult:
    raise AssertionError("validator after a rejection must not run")

def register(api: PluginAPI) -> None:
    api.register_validator("check_approve", check_approve)
    api.register_validator("check_reject", check_reject)
    api.register_validator("check_never", check_never)
'''
    manager = _manager(tmp_path, "ordered_validator", body)
    assert [validator.name for validator in manager.validators] == [
        "check_approve", "check_reject", "check_never"
    ]
    goal, task, artifact = _validation_inputs()
    results = await manager.run_validators(goal=goal, task=task, artifact=artifact)
    assert [name for name, _ in results] == ["check_approve", "check_reject"]
    assert results[0][1].approved is True
    assert results[1][1].approved is False
    assert results[1][1].issues[0].code == "rejected_second"

    empty_manager = PluginManager.from_settings(_settings(tmp_path))
    assert await empty_manager.run_validators(goal=goal, task=task, artifact=artifact) == []


def test_validator_loader_capability_and_name_conflicts(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugins"
    _write_plugin(
        plugin_dir,
        "no_capability",
        '''
def check(context: ValidationContext) -> ValidationResult:
    return ValidationResult(approved=True, score=90, feedback="ok")

def register(api: PluginAPI) -> None:
    api.register_validator("check", check)
''',
        capabilities="[]",
    )
    with pytest.raises(PluginError, match="未声明 validator"):
        PluginManager.from_settings(
            _settings(tmp_path, enabled_plugins=["no_capability"], plugin_dirs=[plugin_dir])
        )

    bad_name_body = '''
def check(context: ValidationContext) -> ValidationResult:
    return ValidationResult(approved=True, score=90, feedback="ok")

def register(api: PluginAPI) -> None:
    api.register_validator("1bad name", check)
'''
    _write_plugin(plugin_dir, "bad_name", bad_name_body)
    with pytest.raises(PluginError, match="名称不合法"):
        PluginManager.from_settings(
            _settings(tmp_path, enabled_plugins=["bad_name"], plugin_dirs=[plugin_dir])
        )

    duplicate_body = '''
def check(context: ValidationContext) -> ValidationResult:
    return ValidationResult(approved=True, score=90, feedback="ok")

def register(api: PluginAPI) -> None:
    api.register_validator("same_validator", check)
'''
    _write_plugin(plugin_dir, "duplicate_one", duplicate_body)
    _write_plugin(plugin_dir, "duplicate_two", duplicate_body)
    with pytest.raises(PluginError, match="校验器名称冲突"):
        PluginManager.from_settings(
            _settings(
                tmp_path,
                enabled_plugins=["duplicate_one", "duplicate_two"],
                plugin_dirs=[plugin_dir],
            )
        )


async def test_validator_failures_and_timeouts_fail_closed(tmp_path: Path) -> None:
    goal, task, artifact = _validation_inputs()

    bad_return = _manager(
        tmp_path, "bad_return",
        '''
def returns_string(context: ValidationContext):
    return "not a ValidationResult"

def register(api: PluginAPI) -> None:
    api.register_validator("bad_return", returns_string)
''',
    )
    results = await bad_return.run_validators(goal=goal, task=task, artifact=artifact)
    assert results[0][1].approved is False
    assert results[0][1].issues[0].code == "validator_error"
    assert "必须返回 ValidationResult" in results[0][1].feedback

    raising = _manager(
        tmp_path, "raising",
        '''
def raises(context: ValidationContext) -> ValidationResult:
    raise RuntimeError("validator boom")

def register(api: PluginAPI) -> None:
    api.register_validator("raises", raises)
''',
    )
    results = await raising.run_validators(goal=goal, task=task, artifact=artifact)
    assert results[0][1].approved is False
    assert results[0][1].issues[0].code == "validator_error"
    assert "RuntimeError: validator boom" in results[0][1].feedback

    slow = _manager(
        tmp_path, "slow",
        '''
async def slow(context: ValidationContext) -> ValidationResult:
    await asyncio.sleep(5)
    return ValidationResult(approved=True, score=90, feedback="late")

def register(api: PluginAPI) -> None:
    api.register_validator("slow", slow)
''',
        validator_timeout_seconds=0.05,
    )
    results = await slow.run_validators(goal=goal, task=task, artifact=artifact)
    assert results[0][1].approved is False
    assert results[0][1].issues[0].code == "validator_error"
    assert "超时" in results[0][1].feedback


async def test_example_placeholder_validator_plugin(tmp_path: Path) -> None:
    settings = _settings(
        tmp_path,
        enabled_plugins=["placeholder_validator"],
        plugin_dirs=[ROOT / "plugins"],
    )
    manager = PluginManager.from_settings(settings)
    assert [validator.name for validator in manager.validators] == ["no_placeholders"]
    goal, task, bad_artifact = _validation_inputs("TODO: finish this section")
    rejected = await manager.run_validators(goal=goal, task=task, artifact=bad_artifact)
    assert rejected[0][1].approved is False
    assert rejected[0][1].issues[0].code == "placeholder_detected"

    goal, task, good_artifact = _validation_inputs("完整、可直接使用的结果。")
    approved = await manager.run_validators(goal=goal, task=task, artifact=good_artifact)
    assert approved[0][1].approved is True


def test_validator_timeout_setting_is_validated() -> None:
    assert Settings(_env_file=None, validator_timeout_seconds=30.0).validator_timeout_seconds == 30.0
    with pytest.raises(ValidationError):
        Settings(_env_file=None, validator_timeout_seconds=0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, validator_timeout_seconds=601)


# ------------------------------------------------------------------ engine integration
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


class ApprovingQueen:
    def __init__(self) -> None:
        self.review_calls = 0

    async def plan(self, goal: Goal, *, available_tools: Sequence[str] = ()) -> PlanDraft:
        return PlanDraft(
            summary="计划",
            tasks=[
                TaskSpec(
                    key="T1",
                    title="任务",
                    description="生成内容",
                    acceptance_criteria=["完成"],
                    complexity=1,
                )
            ],
        )

    async def review(
        self, goal: Goal, task: Task, artifact: Artifact, *, upstream_context: str = ""
    ) -> ValidationResult:
        self.review_calls += 1
        return ValidationResult(approved=True, score=95, feedback="通过")

    async def synthesize(
        self, goal: Goal, tasks: Sequence[Task], artifacts: Sequence[Artifact]
    ) -> str:
        return "# 最终交付物\n\n" + "\n\n".join(artifact.content for artifact in artifacts)


def _worker_response(content: str) -> LLMResponse:
    payload = json.dumps(
        {"summary": "摘要", "content": content, "memory_notes": []}, ensure_ascii=False
    )
    return LLMResponse(
        provider="ollama",
        model="small-model",
        content=payload,
        finish_reason=FinishReason.STOP,
        usage=TokenUsage(input_tokens=5, output_tokens=3),
    )


async def test_engine_runs_validator_plugins_before_queen_review_and_retries(
    tmp_path: Path,
) -> None:
    plugin_dir = tmp_path / "plugins"
    _write_plugin(plugin_dir, "content_validator", _REJECT_BAD_BODY)
    settings = _settings(
        tmp_path,
        enabled_plugins=["content_validator"],
        plugin_dirs=[plugin_dir],
    )
    manager = PluginManager.from_settings(settings)
    db = Database(":memory:")
    await db.initialize()
    gateway = RecordingGateway([_worker_response("BAD output"), _worker_response("good output")])
    router = ModelRouter(
        settings,
        cloud_gateway=None,
        local_gateway=gateway,  # type: ignore[arg-type]
        local_small_model="small-model",
        local_strong_model=None,
    )
    queen = ApprovingQueen()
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
            GoalCreate(prompt="校验集成", title="校验集成", allow_cloud_workers=False)
        )
        assert result.goal.status is GoalStatus.COMPLETED
        assert result.final_path is not None
        assert len(gateway.calls) == 2
        assert queen.review_calls == 1
        assert "please remove BAD" in (gateway.calls[1][0].messages[1].content or "")
        task = (await TaskRepository(db).list_by_goal(result.goal.id))[0]
        assert task.status.value == "completed" and task.attempts == 2
        records = await ValidationRepository(db).list_by_task(task.id)
        assert [record.validator for record in records] == [
            ValidatorKind.PLUGIN,
            ValidatorKind.PLUGIN,
            ValidatorKind.QUEEN_REVIEW,
        ]
        assert [record.validator_name for record in records] == [
            "no_bad_words",
            "no_bad_words",
            settings.verifier_model,
        ]
        assert [record.verdict.value for record in records] == [
            "revise", "approved", "approved"
        ]
        assert "good output" in result.final_path.read_text(encoding="utf-8")
    finally:
        await db.close()
