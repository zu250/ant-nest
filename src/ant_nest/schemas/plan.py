"""Queen plan schemas and DAG validation.

``PlanDraft`` is the structured output produced by the Queen. It validates
uniqueness of task keys, dependency references and acyclicity. The configured
task-count cap lives in application settings, so callers use
:func:`validate_plan_limits` with ``Settings.max_tasks`` after Pydantic
validation.
"""

from __future__ import annotations

import heapq
from collections.abc import Sequence
from typing import Annotated

from pydantic import Field, StringConstraints, ValidationInfo, field_validator, model_validator

from ant_nest.errors import PlanValidationError
from ant_nest.schemas.common import (
    AntModel,
    CriterionText,
    DescriptionText,
    ShortText,
    SummaryText,
    dedupe_in_order,
)
from ant_nest.schemas.enums import OutputFormat

MAX_PLAN_TASKS_HARD_LIMIT = 100
PLAN_KEY_PATTERN = r"^[A-Za-z][A-Za-z0-9_-]{0,31}$"
TOOL_NAME_PATTERN = r"^[A-Za-z][A-Za-z0-9_-]{0,63}$"

TaskKey = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=32,
        pattern=PLAN_KEY_PATTERN,
    ),
]
ToolName = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=64,
        pattern=TOOL_NAME_PATTERN,
    ),
]


class TaskSpec(AntModel):
    """One planned task. ``key`` is a plan-local reference resolved to a task ID on persist."""

    key: TaskKey
    title: ShortText
    description: DescriptionText
    acceptance_criteria: list[CriterionText] = Field(min_length=1, max_length=8)
    priority: int = Field(default=50, ge=0, le=100)
    complexity: int = Field(default=3, ge=1, le=5)
    depends_on: list[TaskKey] = Field(default_factory=list, max_length=MAX_PLAN_TASKS_HARD_LIMIT - 1)
    output_format: OutputFormat = OutputFormat.MARKDOWN
    requested_tools: list[ToolName] = Field(default_factory=list, max_length=8)

    @field_validator("acceptance_criteria")
    @classmethod
    def _unique_criteria(cls, values: list[str]) -> list[str]:
        return dedupe_in_order(values)

    @field_validator("depends_on")
    @classmethod
    def _normalize_dependencies(
        cls, values: list[str], info: ValidationInfo
    ) -> list[str]:
        cleaned = dedupe_in_order(values)
        key = info.data.get("key")
        if key is not None and key in cleaned:
            raise ValueError(f"任务 {key} 不能依赖自身")
        return cleaned

    @field_validator("requested_tools")
    @classmethod
    def _unique_tools(cls, values: list[str]) -> list[str]:
        return dedupe_in_order(values)


def _compute_topological_order(tasks: Sequence[TaskSpec]) -> list[str]:
    """Return a deterministic topological order or raise ValueError.

    Kahn's algorithm chooses the ready task that appears earliest in the
    original plan (via a min-heap of plan indices). This yields the
    lexicographically smallest topological order with respect to plan order.
    """
    keys = [task.key for task in tasks]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise ValueError(f"任务 key 重复: {', '.join(duplicates)}")

    known = set(keys)
    for task in tasks:
        unknown = [dependency for dependency in task.depends_on if dependency not in known]
        if unknown:
            raise ValueError(
                f"任务 {task.key} 依赖了不存在的 key: {', '.join(unknown)}"
            )

    indegree = {task.key: len(task.depends_on) for task in tasks}
    dependents: dict[str, list[str]] = {task.key: [] for task in tasks}
    for task in tasks:
        for dependency in task.depends_on:
            dependents[dependency].append(task.key)

    order_index = {task.key: index for index, task in enumerate(tasks)}
    ready: list[int] = [
        order_index[task.key] for task in tasks if indegree[task.key] == 0
    ]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        key = keys[heapq.heappop(ready)]
        order.append(key)
        for dependent in dependents[key]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                heapq.heappush(ready, order_index[dependent])

    if len(order) != len(tasks):
        cyclic = [task.key for task in tasks if task.key not in set(order)]
        raise ValueError(f"任务依赖图存在环，涉及任务: {', '.join(cyclic)}")
    return order


class PlanDraft(AntModel):
    """Structured plan returned by the Queen before persistence."""

    summary: SummaryText
    tasks: list[TaskSpec] = Field(min_length=1, max_length=MAX_PLAN_TASKS_HARD_LIMIT)

    @model_validator(mode="after")
    def _validate_graph(self) -> "PlanDraft":
        _compute_topological_order(self.tasks)
        return self

    def topological_order(self) -> list[str]:
        """Return task keys in deterministic dependency order."""
        return _compute_topological_order(self.tasks)

    def task_by_key(self) -> dict[str, TaskSpec]:
        return {task.key: task for task in self.tasks}


def validate_plan_limits(draft: PlanDraft, *, max_tasks: int) -> list[str]:
    """Enforce the configured task-count cap and return the topological order.

    Raises:
        PlanValidationError: if ``max_tasks`` is invalid or the plan is too large.
    """
    if max_tasks < 1:
        raise PlanValidationError(
            f"max_tasks 必须大于等于 1，当前为 {max_tasks}",
            details={"max_tasks": max_tasks},
        )
    if len(draft.tasks) > max_tasks:
        raise PlanValidationError(
            f"计划包含 {len(draft.tasks)} 个任务，超过上限 {max_tasks}",
            details={"task_count": len(draft.tasks), "max_tasks": max_tasks},
        )
    return draft.topological_order()
