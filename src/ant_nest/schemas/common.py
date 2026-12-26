"""Shared primitives for ANT NEST Pydantic schemas.

This module intentionally contains no business logic. It centralises the base
model configuration, bounded string types, UTC timestamps and the canonical ID
factories used across goals, tasks, runs, artifacts and ledger records.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timezone
from typing import Annotated, TypeAlias
from uuid import uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, StringConstraints


def utc_now() -> datetime:
    """Return the current timezone-aware UTC time."""
    return datetime.now(timezone.utc)


# All persisted timestamps must be timezone-aware so SQLite round-trips and
# comparisons never mix local and UTC times silently.
Timestamp: TypeAlias = AwareDatetime


class AntModel(BaseModel):
    """Strict base model: reject unknown fields and validate on assignment."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# ------------------------------------------------------------------ bounded text types
Identifier = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)
]
NameText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
]
ShortText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)
]
DescriptionText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)
]
SummaryText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
]
CriterionText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)
]
PromptText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=20_000)
]
ContentText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200_000)
]
ArtifactContentText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300_000)
]
NoteText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)
]
FeedbackText = Annotated[
    str, StringConstraints(strip_whitespace=True, max_length=4000)
]


def dedupe_in_order(values: Iterable[str]) -> list[str]:
    """Remove duplicates while preserving first-seen order."""
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


# ------------------------------------------------------------------ ID factories
def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex}"


def new_goal_id() -> str:
    return _new_id("g")


def new_plan_id() -> str:
    return _new_id("plan")


def new_task_id() -> str:
    return _new_id("tsk")


def new_run_id() -> str:
    return _new_id("run")


def new_worker_id() -> str:
    return _new_id("wrk")


def new_artifact_id() -> str:
    return _new_id("art")


def new_memory_id() -> str:
    return _new_id("mem")


def new_validation_id() -> str:
    return _new_id("val")


def new_llm_call_id() -> str:
    return _new_id("call")


def new_reservation_id() -> str:
    return _new_id("res")
