"""Provider-independent goal control helpers (currently cancellation)."""

from __future__ import annotations

from datetime import datetime

from ant_nest.errors import ConflictError, NotFoundError
from ant_nest.schemas import Goal, GoalStatus, RunStatus, TaskStatus, utc_now
from ant_nest.storage import (
    Database,
    GoalRepository,
    ReservationRepository,
    RunRepository,
    TaskRepository,
)


async def cancel_goal(
    db: Database, goal_id: str, *, now: datetime | None = None
) -> Goal:
    """Mark a non-terminal goal cancelled and clean its tasks, runs and holds."""
    moment = now or utc_now()
    goals = GoalRepository(db)
    tasks_repo = TaskRepository(db)
    runs_repo = RunRepository(db)
    reservations_repo = ReservationRepository(db)
    async with db.transaction():
        goal = await goals.get(goal_id)
        if goal is None:
            raise NotFoundError(f"目标不存在: {goal_id}")
        if goal.is_terminal:
            return goal
        for task in await tasks_repo.list_by_goal(goal_id):
            if task.is_terminal:
                continue
            await tasks_repo.save(
                task.model_copy(
                    update={
                        "status": TaskStatus.CANCELLED,
                        "updated_at": moment,
                        "completed_at": moment,
                        "next_run_at": None,
                        "error_code": "cancelled",
                        "error_message": "目标已取消。",
                    }
                )
            )
        for run in await runs_repo.list_running(goal_id):
            await runs_repo.save(
                run.model_copy(
                    update={
                        "status": RunStatus.CANCELLED,
                        "heartbeat_at": moment,
                        "finished_at": moment,
                        "error_code": "cancelled",
                        "error_message": "目标已取消。",
                    }
                )
            )
        for reservation in await reservations_repo.list_active(goal_id):
            try:
                await reservations_repo.release(reservation.id, now=moment)
            except ConflictError:
                continue
        cancelled = goal.model_copy(
            update={
                "status": GoalStatus.CANCELLED,
                "cancel_requested": True,
                "pause_reason": None,
                "error_code": "cancelled",
                "error_message": "用户已取消目标。",
                "updated_at": moment,
                "finished_at": moment,
            }
        )
        await goals.save(cancelled)
        return cancelled


__all__ = ["cancel_goal"]
