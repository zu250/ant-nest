"""Goal schemas: the user request and its durable lifecycle state."""

from __future__ import annotations

from decimal import Decimal

from pydantic import Field, field_validator, model_validator

from ant_nest.schemas.common import (
    AntModel,
    FeedbackText,
    Identifier,
    NameText,
    PromptText,
    ShortText,
    Timestamp,
    dedupe_in_order,
    new_goal_id,
    utc_now,
)
from ant_nest.schemas.enums import GOAL_TERMINAL_STATUSES, ExecutionMode, GoalStatus


class GoalCreate(AntModel):
    """Validated user input before global defaults are applied.

    ``budget_usd``, ``token_budget`` and ``allow_cloud_workers`` are optional:
    when omitted the engine fills them from application settings.
    """

    prompt: PromptText
    title: ShortText | None = None
    constraints: list[ShortText] = Field(default_factory=list, max_length=20)
    acceptance_criteria: list[ShortText] = Field(default_factory=list, max_length=20)
    priority: int = Field(default=50, ge=0, le=100)
    budget_usd: Decimal | None = Field(default=None, ge=0)
    token_budget: int | None = Field(default=None, ge=0)
    allow_cloud_workers: bool | None = None
    execution_mode: ExecutionMode | None = None
    api_call_budget: int | None = Field(default=None, ge=0)

    @field_validator("constraints", "acceptance_criteria")
    @classmethod
    def _unique_text_lists(cls, values: list[str]) -> list[str]:
        return dedupe_in_order(values)

    def resolved_title(self) -> str:
        """Return an explicit title or derive a compact one from the prompt."""
        if self.title:
            return self.title
        compact = " ".join(self.prompt.split())
        if len(compact) <= 80:
            return compact
        return compact[:77].rstrip() + "..."


class Goal(AntModel):
    """A persisted goal. ``budget_usd == 0`` and ``token_budget == 0`` mean unlimited."""

    id: Identifier = Field(default_factory=new_goal_id)
    prompt: PromptText
    title: ShortText
    constraints: list[ShortText] = Field(default_factory=list, max_length=20)
    acceptance_criteria: list[ShortText] = Field(default_factory=list, max_length=20)
    priority: int = Field(default=50, ge=0, le=100)
    status: GoalStatus = GoalStatus.PLANNING

    budget_usd: Decimal = Field(default=Decimal("0"), ge=0)
    token_budget: int = Field(default=0, ge=0)
    allow_cloud_workers: bool = True
    execution_mode: ExecutionMode = ExecutionMode.LEGACY
    # 0 means unlimited; otherwise this caps actual cloud provider attempts.
    api_call_budget: int = Field(default=0, ge=0)

    plan_version: int = Field(default=0, ge=0)
    pause_reason: ShortText | None = None
    cancel_requested: bool = False
    error_code: NameText | None = None
    error_message: FeedbackText | None = None
    final_artifact_id: Identifier | None = None

    created_at: Timestamp = Field(default_factory=utc_now)
    updated_at: Timestamp = Field(default_factory=utc_now)
    finished_at: Timestamp | None = None

    @field_validator("constraints", "acceptance_criteria")
    @classmethod
    def _unique_text_lists(cls, values: list[str]) -> list[str]:
        return dedupe_in_order(values)

    @model_validator(mode="after")
    def _check_timestamps(self) -> "Goal":
        if self.updated_at < self.created_at:
            raise ValueError("updated_at 不能早于 created_at")
        if self.finished_at is not None and self.finished_at < self.created_at:
            raise ValueError("finished_at 不能早于 created_at")
        return self

    @classmethod
    def from_create(
        cls,
        create: GoalCreate,
        *,
        default_budget_usd: Decimal,
        default_token_budget: int,
        default_allow_cloud_workers: bool,
        default_execution_mode: ExecutionMode = ExecutionMode.LEGACY,
        default_api_call_budget: int = 0,
    ) -> "Goal":
        """Build a new PLANNING goal, resolving omitted values from settings."""
        budget_usd = (
            create.budget_usd
            if create.budget_usd is not None
            else default_budget_usd
        )
        token_budget = (
            create.token_budget
            if create.token_budget is not None
            else default_token_budget
        )
        allow_cloud = (
            create.allow_cloud_workers
            if create.allow_cloud_workers is not None
            else default_allow_cloud_workers
        )
        execution_mode = (
            create.execution_mode
            if create.execution_mode is not None
            else default_execution_mode
        )
        api_call_budget = (
            create.api_call_budget
            if create.api_call_budget is not None
            else default_api_call_budget
        )
        return cls(
            prompt=create.prompt,
            title=create.resolved_title(),
            constraints=list(create.constraints),
            acceptance_criteria=list(create.acceptance_criteria),
            priority=create.priority,
            budget_usd=budget_usd,
            token_budget=token_budget,
            allow_cloud_workers=allow_cloud,
            execution_mode=execution_mode,
            api_call_budget=api_call_budget,
        )

    @property
    def is_terminal(self) -> bool:
        return self.status in GOAL_TERMINAL_STATUSES
