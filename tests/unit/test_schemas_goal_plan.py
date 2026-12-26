"""Tests for ID factories, goal schemas, plan DAG validation and task/run schemas."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest
from pydantic import ValidationError

from ant_nest.errors import PlanValidationError
from ant_nest.schemas import (
    Goal,
    GoalCreate,
    GoalStatus,
    OutputFormat,
    PlanDraft,
    RunStatus,
    Task,
    TaskDependency,
    TaskRun,
    TaskSpec,
    TaskStatus,
    new_artifact_id,
    new_goal_id,
    new_llm_call_id,
    new_memory_id,
    new_plan_id,
    new_reservation_id,
    new_run_id,
    new_task_id,
    new_validation_id,
    new_worker_id,
    utc_now,
    validate_plan_limits,
)


def _spec(key: str, **overrides: object) -> TaskSpec:
    data: dict[str, object] = {
        "key": key,
        "title": f"任务 {key}",
        "description": f"完成 {key}",
        "acceptance_criteria": ["结果满足验收标准"],
    }
    data.update(overrides)
    return TaskSpec(**data)  # type: ignore[arg-type]


def test_id_factories_are_unique_and_prefixed() -> None:
    factories = [
        (new_goal_id, "g"),
        (new_plan_id, "plan"),
        (new_task_id, "tsk"),
        (new_run_id, "run"),
        (new_worker_id, "wrk"),
        (new_artifact_id, "art"),
        (new_memory_id, "mem"),
        (new_validation_id, "val"),
        (new_llm_call_id, "call"),
        (new_reservation_id, "res"),
    ]
    for factory, prefix in factories:
        values = [factory() for _ in range(25)]
        assert len(set(values)) == 25
        assert all(
            re.fullmatch(rf"{prefix}_[0-9a-f]{{32}}", value) for value in values
        )


def test_goal_create_resolves_title_and_normalizes_lists() -> None:
    create = GoalCreate(
        prompt="  第一行\n第二行  ",
        constraints=[" a ", "a", "b"],
        acceptance_criteria=[" 验收一 ", "验收一", "验收二"],
        budget_usd=0,
        allow_cloud_workers=False,
    )
    assert create.prompt == "第一行\n第二行"
    assert create.resolved_title() == "第一行 第二行"
    assert create.constraints == ["a", "b"]
    assert create.acceptance_criteria == ["验收一", "验收二"]
    assert create.budget_usd == Decimal("0")
    assert create.allow_cloud_workers is False

    explicit = GoalCreate(prompt="原始目标", title="自定义标题")
    assert explicit.resolved_title() == "自定义标题"

    long_prompt = GoalCreate(prompt="字" * 200)
    title = long_prompt.resolved_title()
    assert len(title) == 80
    assert title.endswith("...")


def test_goal_from_create_uses_defaults_and_explicit_overrides() -> None:
    defaults = {
        "default_budget_usd": Decimal("2.00"),
        "default_token_budget": 5000,
        "default_allow_cloud_workers": True,
    }
    goal = Goal.from_create(GoalCreate(prompt="分析一个目标"), **defaults)

    assert goal.id.startswith("g_")
    assert goal.title == "分析一个目标"
    assert goal.status is GoalStatus.PLANNING
    assert goal.is_terminal is False
    assert goal.budget_usd == Decimal("2.00")
    assert goal.token_budget == 5000
    assert goal.allow_cloud_workers is True
    assert goal.plan_version == 0
    assert goal.final_artifact_id is None

    overridden = Goal.from_create(
        GoalCreate(
            prompt="另一个目标",
            budget_usd=Decimal("0"),
            token_budget=0,
            allow_cloud_workers=False,
        ),
        **defaults,
    )
    assert overridden.budget_usd == Decimal("0")
    assert overridden.token_budget == 0
    assert overridden.allow_cloud_workers is False


def test_goal_status_and_timestamp_validation() -> None:
    now = utc_now()
    for status in (GoalStatus.COMPLETED, GoalStatus.FAILED, GoalStatus.CANCELLED):
        goal = Goal(prompt="目标", title="标题", status=status)
        assert goal.is_terminal is True
    assert Goal(prompt="目标", title="标题", status=GoalStatus.PAUSED).is_terminal is False

    with pytest.raises(ValidationError):
        Goal(prompt="目标", title="标题", budget_usd=Decimal("-0.01"))
    with pytest.raises(ValidationError):
        Goal(prompt="目标", title="标题", created_at=now, updated_at=now - timedelta(seconds=1))
    with pytest.raises(ValidationError):
        Goal(prompt="目标", title="标题", created_at=datetime(2026, 1, 1), updated_at=now)
    with pytest.raises(ValidationError):
        Goal(prompt="   ", title="标题")
    with pytest.raises(ValidationError):
        Goal(prompt="目标", title="标题", unknown_field="x")  # type: ignore[call-arg]


def test_plan_draft_topological_order_and_lookup() -> None:
    draft = PlanDraft(
        summary="先分析再综合",
        tasks=[
            _spec("T3", depends_on=["T1", "T2"]),
            _spec("T1"),
            _spec("T4"),
            _spec("T2", depends_on=["T1"]),
        ],
    )

    assert draft.topological_order() == ["T1", "T4", "T2", "T3"]
    assert set(draft.task_by_key()) == {"T1", "T2", "T3", "T4"}


def test_task_spec_normalizes_and_validates_fields() -> None:
    spec = _spec(
        "T1",
        depends_on=["T2", "T2"],
        requested_tools=["word_count", " word_count "],
        acceptance_criteria=[" 标准 ", "标准"],
        output_format="json",
        priority=100,
        complexity=5,
    )
    assert spec.depends_on == ["T2"]
    assert spec.requested_tools == ["word_count"]
    assert spec.acceptance_criteria == ["标准"]
    assert spec.output_format is OutputFormat.JSON

    with pytest.raises(ValidationError, match="不能依赖自身"):
        _spec("T1", depends_on=["T1"])
    with pytest.raises(ValidationError):
        _spec("1invalid")
    with pytest.raises(ValidationError):
        _spec("T1", priority=101)
    with pytest.raises(ValidationError):
        _spec("T1", complexity=6)
    with pytest.raises(ValidationError):
        _spec("T1", acceptance_criteria=[])
    with pytest.raises(ValidationError):
        _spec("T1", output_format="html")
    with pytest.raises(ValidationError):
        _spec("T1", unexpected="x")


def test_plan_draft_rejects_invalid_graphs() -> None:
    with pytest.raises(ValidationError, match="重复"):
        PlanDraft(summary="重复 key", tasks=[_spec("T1"), _spec("T1")])

    with pytest.raises(ValidationError, match="不存在"):
        PlanDraft(summary="未知依赖", tasks=[_spec("T1", depends_on=["T9"])])

    with pytest.raises(ValidationError, match="环"):
        PlanDraft(
            summary="循环依赖",
            tasks=[
                _spec("T1", depends_on=["T2"]),
                _spec("T2", depends_on=["T1"]),
            ],
        )

    with pytest.raises(ValidationError):
        PlanDraft(summary="空计划", tasks=[])

    too_many = [_spec(f"T{index}") for index in range(101)]
    with pytest.raises(ValidationError):
        PlanDraft(summary="超过硬上限", tasks=too_many)


def test_validate_plan_limits_enforces_configured_cap() -> None:
    draft = PlanDraft(
        summary="三个任务",
        tasks=[_spec("T1"), _spec("T2", depends_on=["T1"]), _spec("T3")],
    )

    assert validate_plan_limits(draft, max_tasks=3) == ["T1", "T2", "T3"]

    with pytest.raises(PlanValidationError) as excinfo:
        validate_plan_limits(draft, max_tasks=2)
    assert excinfo.value.details["task_count"] == 3
    assert excinfo.value.details["max_tasks"] == 2

    with pytest.raises(PlanValidationError):
        validate_plan_limits(draft, max_tasks=0)


def test_plan_draft_json_round_trip() -> None:
    draft = PlanDraft(
        summary="JSON 往返",
        tasks=[_spec("T1", output_format="json", depends_on=[])],
    )
    payload = draft.model_dump(mode="json")
    assert payload["tasks"][0]["output_format"] == "json"

    restored = PlanDraft.model_validate(payload)
    assert restored == draft


def test_task_from_spec_and_id_uniqueness() -> None:
    spec = _spec("T2", priority=80, complexity=4, requested_tools=["word_count"])
    first = Task.from_spec(spec, goal_id="g_demo", depends_on=["tsk_dep"], max_attempts=4)
    second = Task.from_spec(spec, goal_id="g_demo")

    assert first.id.startswith("tsk_")
    assert first.id != second.id
    assert first.plan_key == "T2"
    assert first.status is TaskStatus.PENDING
    assert first.attempts == 0
    assert first.max_attempts == 4
    assert first.remaining_attempts == 4
    assert first.is_terminal is False
    assert first.depends_on == ["tsk_dep"]
    assert first.priority == 80
    assert first.complexity == 4
    assert first.requested_tools == ["word_count"]


def test_task_validation_rules() -> None:
    now = utc_now()
    with pytest.raises(ValidationError, match="attempts"):
        Task(
            goal_id="g_demo",
            title="标题",
            description="描述",
            acceptance_criteria=["标准"],
            max_attempts=3,
            attempts=4,
        )

    with pytest.raises(ValidationError, match="不能依赖自身"):
        Task(
            id="tsk_self",
            goal_id="g_demo",
            title="标题",
            description="描述",
            acceptance_criteria=["标准"],
            depends_on=["tsk_self"],
        )

    with pytest.raises(ValidationError):
        Task(
            goal_id="g_demo",
            title="标题",
            description="描述",
            acceptance_criteria=["标准"],
            created_at=now,
            updated_at=now - timedelta(seconds=1),
        )

    with pytest.raises(ValidationError):
        Task(
            goal_id="g_demo",
            title="标题",
            description="描述",
            acceptance_criteria=["标准"],
            created_at=now,
            completed_at=now - timedelta(seconds=1),
        )

    deduped = Task(
        goal_id="g_demo",
        title="标题",
        description="描述",
        acceptance_criteria=["标准", "标准"],
        depends_on=["tsk_a", "tsk_a"],
    )
    assert deduped.acceptance_criteria == ["标准"]
    assert deduped.depends_on == ["tsk_a"]
    assert deduped.is_terminal is False

    for status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED):
        task = Task(
            goal_id="g_demo",
            title="标题",
            description="描述",
            acceptance_criteria=["标准"],
            status=status,
        )
        assert task.is_terminal is True


def test_task_dependency_and_task_run_rules() -> None:
    with pytest.raises(ValidationError, match="不能依赖自身"):
        TaskDependency(task_id="tsk_a", depends_on_task_id="tsk_a")
    edge = TaskDependency(task_id="tsk_b", depends_on_task_id="tsk_a")
    assert edge.task_id == "tsk_b"

    now = utc_now()
    run = TaskRun(
        task_id="tsk_a",
        goal_id="g_demo",
        attempt_no=1,
        route="local_small",
        provider="ollama",
        model="example-local-model",
        started_at=now,
        heartbeat_at=now,
    )
    retry = TaskRun(task_id="tsk_a", goal_id="g_demo", attempt_no=2)

    assert run.id.startswith("run_")
    assert run.worker_id.startswith("wrk_")
    assert run.id != retry.id
    assert run.worker_id != retry.worker_id
    assert run.task_id == retry.task_id == "tsk_a"
    assert run.is_terminal is False

    finished = TaskRun(
        task_id="tsk_a",
        goal_id="g_demo",
        attempt_no=1,
        status=RunStatus.SUCCEEDED,
        started_at=now,
        heartbeat_at=now,
        finished_at=now + timedelta(seconds=2),
    )
    assert finished.is_terminal is True

    with pytest.raises(ValidationError, match="attempt_no"):
        TaskRun(task_id="tsk_a", goal_id="g_demo", attempt_no=0)
    with pytest.raises(ValidationError, match="heartbeat_at"):
        TaskRun(
            task_id="tsk_a",
            goal_id="g_demo",
            attempt_no=1,
            started_at=now,
            heartbeat_at=now - timedelta(seconds=1),
        )
    with pytest.raises(ValidationError, match="finished_at"):
        TaskRun(
            task_id="tsk_a",
            goal_id="g_demo",
            attempt_no=1,
            started_at=now,
            heartbeat_at=now,
            finished_at=now - timedelta(seconds=1),
        )
    with pytest.raises(ValidationError):
        TaskRun(
            task_id="tsk_a",
            goal_id="g_demo",
            attempt_no=1,
            started_at=datetime(2026, 1, 1, tzinfo=timezone.utc).replace(tzinfo=None),
            heartbeat_at=now,
        )
