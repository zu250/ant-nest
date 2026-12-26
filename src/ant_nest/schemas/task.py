"""Task, dependency and worker-run schemas.

A :class:`Task` owns the globally unique ``task_id``. Every execution attempt
creates a :class:`TaskRun` with its own ``run_id`` and ``worker_id``; retries
reuse the task ID while producing fresh run/worker IDs.
"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import Field, field_validator, model_validator

from ant_nest.schemas.common import (
    AntModel,
    CriterionText,
    DescriptionText,
    FeedbackText,
    Identifier,
    NameText,
    ShortText,
    Timestamp,
    dedupe_in_order,
    new_run_id,
    new_task_id,
    new_worker_id,
    utc_now,
)
from ant_nest.schemas.enums import (
    RUN_TERMINAL_STATUSES,
    TASK_TERMINAL_STATUSES,
    OutputFormat,
    RouteTier,
    RunStatus,
    TaskStatus,
)
from ant_nest.schemas.plan import TaskKey, TaskSpec, ToolName


class Task(AntModel):
    """A planned unit of work and its queue state."""

    id: Identifier = Field(default_factory=new_task_id)
    goal_id: Identifier
    plan_key: TaskKey | None = None
    title: ShortText
    description: DescriptionText
    acceptance_criteria: list[CriterionText] = Field(min_length=1, max_length=8)
    priority: int = Field(default=50, ge=0, le=100)
    complexity: int = Field(default=3, ge=1, le=5)
    output_format: OutputFormat = OutputFormat.MARKDOWN
    requested_tools: list[ToolName] = Field(default_factory=list, max_length=8)

    status: TaskStatus = TaskStatus.PENDING
    attempts: int = Field(default=0, ge=0)
    max_attempts: int = Field(default=3, ge=1, le=5)
    depends_on: list[Identifier] = Field(default_factory=list, max_length=100)

    next_run_at: Timestamp | None = None
    validation_feedback: FeedbackText | None = None
    error_code: NameText | None = None
    error_message: FeedbackText | None = None

    created_at: Timestamp = Field(default_factory=utc_now)
    updated_at: Timestamp = Field(default_factory=utc_now)
    completed_at: Timestamp | None = None

    @field_validator("acceptance_criteria")
    @classmethod
    def _unique_criteria(cls, values: list[str]) -> list[str]:
        return dedupe_in_order(values)

    @field_validator("requested_tools")
    @classmethod
    def _unique_tools(cls, values: list[str]) -> list[str]:
        return dedupe_in_order(values)

    @field_validator("depends_on")
    @classmethod
    def _unique_dependencies(cls, values: list[str]) -> list[str]:
        return dedupe_in_order(values)

    @model_validator(mode="after")
    def _check_consistency(self) -> "Task":
        if self.id in self.depends_on:
            raise ValueError("任务不能依赖自身")
        if self.attempts > self.max_attempts:
            raise ValueError("attempts 不能大于 max_attempts")
        if self.updated_at < self.created_at:
            raise ValueError("updated_at 不能早于 created_at")
        if self.completed_at is not None and self.completed_at < self.created_at:
            raise ValueError("completed_at 不能早于 created_at")
        return self

    @classmethod
    def from_spec(
        cls,
        spec: TaskSpec,
        *,
        goal_id: str,
        depends_on: Sequence[str] = (),
        max_attempts: int = 3,
    ) -> "Task":
        """Materialise a task from a plan spec, binding task IDs for dependencies."""
        return cls(
            goal_id=goal_id,
            plan_key=spec.key,
            title=spec.title,
            description=spec.description,
            acceptance_criteria=list(spec.acceptance_criteria),
            priority=spec.priority,
            complexity=spec.complexity,
            output_format=spec.output_format,
            requested_tools=list(spec.requested_tools),
            depends_on=list(depends_on),
            max_attempts=max_attempts,
        )

    @property
    def is_terminal(self) -> bool:
        return self.status in TASK_TERMINAL_STATUSES

    @property
    def remaining_attempts(self) -> int:
        return max(0, self.max_attempts - self.attempts)


class TaskDependency(AntModel):
    """A directed edge ``task_id`` depends on ``depends_on_task_id``."""

    task_id: Identifier
    depends_on_task_id: Identifier

    @model_validator(mode="after")
    def _not_self(self) -> "TaskDependency":
        if self.task_id == self.depends_on_task_id:
            raise ValueError("任务不能依赖自身")
        return self


class TaskRun(AntModel):
    """One execution attempt of a task by a freshly allocated logical worker."""

    id: Identifier = Field(default_factory=new_run_id)
    task_id: Identifier
    goal_id: Identifier
    worker_id: Identifier = Field(default_factory=new_worker_id)
    attempt_no: int = Field(ge=1)
    status: RunStatus = RunStatus.RUNNING

    route: RouteTier | None = None
    provider: NameText | None = None
    model: NameText | None = None

    started_at: Timestamp = Field(default_factory=utc_now)
    heartbeat_at: Timestamp = Field(default_factory=utc_now)
    finished_at: Timestamp | None = None
    error_code: NameText | None = None
    error_message: FeedbackText | None = None

    @model_validator(mode="after")
    def _check_timestamps(self) -> "TaskRun":
        if self.heartbeat_at < self.started_at:
            raise ValueError("heartbeat_at 不能早于 started_at")
        if self.finished_at is not None and self.finished_at < self.started_at:
            raise ValueError("finished_at 不能早于 started_at")
        return self

    @property
    def is_terminal(self) -> bool:
        return self.status in RUN_TERMINAL_STATUSES
