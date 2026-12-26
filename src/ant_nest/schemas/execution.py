"""Execution-time schemas: worker output, artifacts, shared memory and validation."""

from __future__ import annotations

import hashlib
from typing import Annotated

from pydantic import (
    Field,
    StringConstraints,
    computed_field,
    field_validator,
    model_validator,
)

from ant_nest.schemas.common import (
    AntModel,
    ArtifactContentText,
    ContentText,
    FeedbackText,
    Identifier,
    NoteText,
    ShortText,
    SummaryText,
    Timestamp,
    dedupe_in_order,
    new_artifact_id,
    new_memory_id,
    new_validation_id,
    utc_now,
)
from ant_nest.schemas.enums import (
    ArtifactKind,
    ArtifactStatus,
    MemoryKind,
    MemoryStatus,
    ValidationVerdict,
    ValidatorKind,
)

MemoryNoteText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)
]
TagText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=32)
]
MediaType = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=3,
        max_length=100,
        pattern=r"^[a-z0-9.+-]+/[A-Za-z0-9.+-]+$",
    ),
]
ValidationCode = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=64,
        pattern=r"^[a-z][a-z0-9_.-]*$",
    ),
]
IssueMessage = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)
]
ValidatorName = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)
]


class WorkerOutput(AntModel):
    """Structured result a worker must return for every attempt."""

    summary: SummaryText
    content: ContentText
    memory_notes: list[MemoryNoteText] = Field(default_factory=list, max_length=5)

    @field_validator("memory_notes")
    @classmethod
    def _unique_notes(cls, values: list[str]) -> list[str]:
        return dedupe_in_order(values)


class Artifact(AntModel):
    """Durable text artifact.

    Task outputs are DRAFT until validation accepts them; the goal-level FINAL
    artifact is created by the Queen's synthesis and must not belong to a task
    or worker run. ``sha256`` is computed from the UTF-8 content.
    """

    id: Identifier = Field(default_factory=new_artifact_id)
    goal_id: Identifier
    task_id: Identifier | None = None
    run_id: Identifier | None = None
    kind: ArtifactKind
    title: ShortText
    summary: SummaryText | None = None
    media_type: MediaType = "text/markdown"
    status: ArtifactStatus = ArtifactStatus.DRAFT
    content: ArtifactContentText
    created_at: Timestamp = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _check_kind(self) -> "Artifact":
        if self.kind is ArtifactKind.TASK_OUTPUT:
            if self.task_id is None or self.run_id is None:
                raise ValueError("task_output 工件必须绑定 task_id 与 run_id")
            if self.status is ArtifactStatus.FINAL:
                raise ValueError("task_output 工件不能使用 final 状态")
        else:
            if self.task_id is not None or self.run_id is not None:
                raise ValueError("final 工件不能绑定 task_id 或 run_id")
            if self.status is not ArtifactStatus.FINAL:
                raise ValueError("final 工件的状态必须为 final")
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.content.encode("utf-8")).hexdigest()


class MemoryEntry(AntModel):
    """A shared-memory note scoped to one goal.

    Worker-proposed notes start as PROPOSED and become VERIFIED only after the
    producing task passes validation. Constraints/decisions may be created
    without a task_id by the Queen or engine.
    """

    id: Identifier = Field(default_factory=new_memory_id)
    goal_id: Identifier
    task_id: Identifier | None = None
    kind: MemoryKind = MemoryKind.NOTE
    content: NoteText
    status: MemoryStatus = MemoryStatus.PROPOSED
    tags: list[TagText] = Field(default_factory=list, max_length=8)
    created_at: Timestamp = Field(default_factory=utc_now)
    verified_at: Timestamp | None = None

    @field_validator("tags")
    @classmethod
    def _unique_tags(cls, values: list[str]) -> list[str]:
        return dedupe_in_order(values)

    @model_validator(mode="after")
    def _check_timestamps(self) -> "MemoryEntry":
        if self.verified_at is not None and self.verified_at < self.created_at:
            raise ValueError("verified_at 不能早于 created_at")
        return self


class ValidationIssue(AntModel):
    """One concrete problem found by contract, plugin or Queen validation."""

    code: ValidationCode
    message: IssueMessage
    criterion: ShortText | None = None
    evidence: str | None = Field(default=None, max_length=1000)


class ValidationResult(AntModel):
    """Structured verdict returned by the reviewer (also the Queen's JSON schema)."""

    approved: bool
    score: int = Field(ge=0, le=100)
    issues: list[ValidationIssue] = Field(default_factory=list, max_length=20)
    feedback: FeedbackText = ""

    @model_validator(mode="after")
    def _rejection_needs_reason(self) -> "ValidationResult":
        if not self.approved and not self.issues and not self.feedback:
            raise ValueError("未通过的验证结果必须包含 issues 或 feedback")
        return self

    @property
    def verdict(self) -> ValidationVerdict:
        return ValidationVerdict.APPROVED if self.approved else ValidationVerdict.REVISE


class ValidationRecord(AntModel):
    """Persisted outcome of one validator stage for one task attempt."""

    id: Identifier = Field(default_factory=new_validation_id)
    goal_id: Identifier
    task_id: Identifier
    run_id: Identifier
    artifact_id: Identifier
    attempt_no: int = Field(ge=1)
    validator: ValidatorKind
    validator_name: ValidatorName
    verdict: ValidationVerdict
    score: int | None = Field(default=None, ge=0, le=100)
    issues: list[ValidationIssue] = Field(default_factory=list, max_length=20)
    feedback: FeedbackText = ""
    created_at: Timestamp = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _rejection_needs_reason(self) -> "ValidationRecord":
        if (
            self.verdict is ValidationVerdict.REVISE
            and not self.issues
            and not self.feedback
        ):
            raise ValueError("revise 验证记录必须包含 issues 或 feedback")
        return self

    @classmethod
    def from_result(
        cls,
        result: ValidationResult,
        *,
        goal_id: str,
        task_id: str,
        run_id: str,
        artifact_id: str,
        attempt_no: int,
        validator: ValidatorKind,
        validator_name: str | None = None,
    ) -> "ValidationRecord":
        return cls(
            goal_id=goal_id,
            task_id=task_id,
            run_id=run_id,
            artifact_id=artifact_id,
            attempt_no=attempt_no,
            validator=validator,
            validator_name=validator_name or validator.value,
            verdict=result.verdict,
            score=result.score,
            issues=list(result.issues),
            feedback=result.feedback,
        )
