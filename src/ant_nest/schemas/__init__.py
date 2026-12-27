"""Public data contracts for ANT NEST.

Import schemas from this package rather than from individual submodules when
possible; the submodule layout is an implementation detail.
"""

from __future__ import annotations

from ant_nest.schemas.common import (
    AntModel,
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
)
from ant_nest.schemas.enums import (
    GOAL_TERMINAL_STATUSES,
    RUN_TERMINAL_STATUSES,
    TASK_TERMINAL_STATUSES,
    ArtifactKind,
    ArtifactStatus,
    ExecutionMode,
    GoalStatus,
    LLMCallStatus,
    LLMPurpose,
    MemoryKind,
    MemoryStatus,
    OutputFormat,
    PluginCapability,
    RouteTier,
    RunStatus,
    TaskStatus,
    ToolRisk,
    ValidationVerdict,
    ValidatorKind,
)
from ant_nest.schemas.execution import (
    Artifact,
    MemoryEntry,
    ValidationIssue,
    ValidationRecord,
    ValidationResult,
    WorkerOutput,
)
from ant_nest.schemas.goal import Goal, GoalCreate
from ant_nest.schemas.plan import (
    MAX_PLAN_TASKS_HARD_LIMIT,
    PlanDraft,
    TaskSpec,
    validate_plan_limits,
)
from ant_nest.schemas.plugin import (
    PLUGIN_API_VERSION,
    PluginManifest,
    ToolSpec,
)
from ant_nest.schemas.task import Task, TaskDependency, TaskRun
from ant_nest.schemas.usage import (
    BudgetState,
    CostBreakdown,
    LLMCallRecord,
    TokenUsage,
)

__all__ = [
    # shared helpers
    "AntModel",
    "utc_now",
    "new_goal_id",
    "new_plan_id",
    "new_task_id",
    "new_run_id",
    "new_worker_id",
    "new_artifact_id",
    "new_memory_id",
    "new_validation_id",
    "new_llm_call_id",
    "new_reservation_id",
    # enums and sets
    "GoalStatus",
    "TaskStatus",
    "RunStatus",
    "ArtifactKind",
    "ArtifactStatus",
    "MemoryKind",
    "MemoryStatus",
    "ValidatorKind",
    "ValidationVerdict",
    "LLMPurpose",
    "LLMCallStatus",
    "OutputFormat",
    "ToolRisk",
    "RouteTier",
    "PluginCapability",
    "GOAL_TERMINAL_STATUSES",
    "TASK_TERMINAL_STATUSES",
    "RUN_TERMINAL_STATUSES",
    # goal
    "GoalCreate",
    "Goal",
    # plan
    "TaskSpec",
    "PlanDraft",
    "validate_plan_limits",
    "MAX_PLAN_TASKS_HARD_LIMIT",
    # task / run
    "Task",
    "TaskDependency",
    "TaskRun",
    # execution
    "WorkerOutput",
    "Artifact",
    "MemoryEntry",
    "ValidationIssue",
    "ValidationResult",
    "ValidationRecord",
    # usage
    "TokenUsage",
    "CostBreakdown",
    "BudgetState",
    "LLMCallRecord",
    # plugin
    "PLUGIN_API_VERSION",
    "PluginManifest",
    "ToolSpec",
]
