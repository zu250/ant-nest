"""Additive live-progress events for CLI and embedders.

Persisted goal statuses keep their existing lowercase contract. These live
states are what a streaming renderer shows while a goal is in flight.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum


class LiveStatus(StrEnum):
    QUEUED = "QUEUED"
    PLANNING = "PLANNING"
    RUNNING = "RUNNING"
    PARTIAL = "PARTIAL"
    REVIEWING = "REVIEWING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


@dataclass(frozen=True, slots=True)
class ProgressEvent:
    kind: str
    status: LiveStatus | None = None
    goal_id: str | None = None
    task_id: str | None = None
    title: str | None = None
    text: str = ""
    is_final: bool = False


ProgressCallback = Callable[[ProgressEvent], Awaitable[None] | None]


__all__ = ["LiveStatus", "ProgressEvent", "ProgressCallback"]
