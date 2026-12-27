"""String enums shared by the schemas, persistence and orchestration layers.

Values are lowercase snake_case strings so they can be stored directly in
SQLite and serialised to JSON without custom encoders.
"""

from __future__ import annotations

from enum import StrEnum


class GoalStatus(StrEnum):
    PLANNING = "planning"
    RUNNING = "running"
    PAUSED = "paused"
    FINALIZING = "finalizing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TaskStatus(StrEnum):
    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    VALIDATING = "validating"
    RETRY_WAIT = "retry_wait"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ExecutionMode(StrEnum):
    """Execution/cost profile. Legacy keeps the V0.2 call structure."""

    LEGACY = "legacy"
    FAST = "fast"
    BALANCED = "balanced"
    DEEP = "deep"


class RunStatus(StrEnum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    LOST = "lost"


class ArtifactKind(StrEnum):
    TASK_OUTPUT = "task_output"
    FINAL = "final"


class ArtifactStatus(StrEnum):
    DRAFT = "draft"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    SUPERSEDED = "superseded"
    FINAL = "final"


class MemoryKind(StrEnum):
    CONSTRAINT = "constraint"
    DECISION = "decision"
    FACT = "fact"
    NOTE = "note"


class MemoryStatus(StrEnum):
    PROPOSED = "proposed"
    VERIFIED = "verified"
    SUPERSEDED = "superseded"


class ValidatorKind(StrEnum):
    CONTRACT = "contract"
    PLUGIN = "plugin"
    QUEEN_REVIEW = "queen_review"


class ValidationVerdict(StrEnum):
    APPROVED = "approved"
    REVISE = "revise"


class LLMPurpose(StrEnum):
    QUEEN_PLAN = "queen_plan"
    QUEEN_PLAN_REPAIR = "queen_plan_repair"
    WORKER_EXECUTE = "worker_execute"
    QUEEN_REVIEW = "queen_review"
    QUEEN_SYNTHESIZE = "queen_synthesize"


class LLMCallStatus(StrEnum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class OutputFormat(StrEnum):
    MARKDOWN = "markdown"
    TEXT = "text"
    JSON = "json"


class ToolRisk(StrEnum):
    READ_ONLY = "read_only"
    WORKSPACE_WRITE = "workspace_write"
    EXTERNAL = "external"
    SYSTEM = "system"


class RouteTier(StrEnum):
    LOCAL_SMALL = "local_small"
    LOCAL_STRONG = "local_strong"
    CLOUD = "cloud"


class PluginCapability(StrEnum):
    PROVIDER = "provider"
    VALIDATOR = "validator"
    TOOL = "tool"


GOAL_TERMINAL_STATUSES: frozenset[GoalStatus] = frozenset(
    {GoalStatus.COMPLETED, GoalStatus.FAILED, GoalStatus.CANCELLED}
)
TASK_TERMINAL_STATUSES: frozenset[TaskStatus] = frozenset(
    {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED}
)
RUN_TERMINAL_STATUSES: frozenset[RunStatus] = frozenset(
    {
        RunStatus.SUCCEEDED,
        RunStatus.FAILED,
        RunStatus.CANCELLED,
        RunStatus.LOST,
    }
)
