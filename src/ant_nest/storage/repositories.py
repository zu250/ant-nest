"""Typed repositories over the ANT NEST SQLite schema.

Every method validates rows back into the Pydantic schemas. Methods that touch
multiple statements wrap themselves in ``Database.transaction()``; when called
inside an outer transaction they automatically become nested savepoints, so
services can compose operations atomically.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from enum import StrEnum
from typing import Any

from pydantic import Field, model_validator

from ant_nest.errors import ConflictError, NotFoundError
from ant_nest.schemas import (
    Artifact,
    ArtifactKind,
    ArtifactStatus,
    Goal,
    GoalStatus,
    LLMCallRecord,
    LLMPurpose,
    MemoryEntry,
    MemoryKind,
    MemoryStatus,
    RunStatus,
    Task,
    TaskRun,
    TaskStatus,
    ValidationRecord,
)
from ant_nest.schemas.common import (
    AntModel,
    Identifier,
    NameText,
    SummaryText,
    Timestamp,
    new_plan_id,
    new_reservation_id,
    utc_now,
)
from ant_nest.storage.database import Database


# ------------------------------------------------------------------ helpers
def _ts(value: datetime | None) -> str | None:
    """Serialise an aware datetime to a fixed-width, sortable UTC string."""
    if value is None:
        return None
    return (
        value.astimezone(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def _json_dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _json_load(raw: str | None) -> Any:
    return None if raw is None else json.loads(raw)


def _placeholders(count: int) -> str:
    return ", ".join(["?"] * count)


def _enum_values(values: Sequence[Any]) -> list[str]:
    return [value.value if hasattr(value, "value") else str(value) for value in values]


# ------------------------------------------------------------------ storage-only models
class PlanRecord(AntModel):
    """One persisted plan version (raw plan JSON kept for audit)."""

    id: Identifier = Field(default_factory=new_plan_id)
    goal_id: Identifier
    version: int = Field(default=1, ge=1)
    summary: SummaryText
    model: NameText | None = None
    raw_plan: dict[str, Any] | None = None
    created_at: Timestamp = Field(default_factory=utc_now)


class ReservationStatus(StrEnum):
    ACTIVE = "active"
    SETTLED = "settled"
    RELEASED = "released"


class BudgetReservation(AntModel):
    """Budget held before a model call; settled or released afterwards."""

    id: Identifier = Field(default_factory=new_reservation_id)
    goal_id: Identifier
    task_id: Identifier | None = None
    run_id: Identifier | None = None
    purpose: LLMPurpose
    amount_usd: Decimal = Field(ge=Decimal("0"))
    amount_tokens: int = Field(ge=0)
    status: ReservationStatus = ReservationStatus.ACTIVE
    llm_call_id: Identifier | None = None
    created_at: Timestamp = Field(default_factory=utc_now)
    updated_at: Timestamp = Field(default_factory=utc_now)
    expires_at: Timestamp | None = None

    @model_validator(mode="after")
    def _check_consistency(self) -> "BudgetReservation":
        if self.run_id is not None and self.task_id is None:
            raise ValueError("设置 run_id 时必须同时设置 task_id")
        if self.updated_at < self.created_at:
            raise ValueError("updated_at 不能早于 created_at")
        if self.expires_at is not None and self.expires_at < self.created_at:
            raise ValueError("expires_at 不能早于 created_at")
        if (
            self.llm_call_id is not None
            and self.status is not ReservationStatus.SETTLED
        ):
            raise ValueError("只有 settled 预留才能绑定 llm_call_id")
        return self


class EngineLease(AntModel):
    """The single-engine lease row."""

    name: NameText = "engine"
    owner_id: Identifier
    acquired_at: Timestamp
    heartbeat_at: Timestamp
    expires_at: Timestamp

    @model_validator(mode="after")
    def _check_timestamps(self) -> "EngineLease":
        if self.heartbeat_at < self.acquired_at:
            raise ValueError("heartbeat_at 不能早于 acquired_at")
        if self.expires_at < self.heartbeat_at:
            raise ValueError("expires_at 不能早于 heartbeat_at")
        return self


# ------------------------------------------------------------------ row mappers
def _goal_from_row(row: Any) -> Goal:
    data = dict(row)
    data["constraints"] = json.loads(data.pop("constraints_json"))
    data["acceptance_criteria"] = json.loads(data.pop("acceptance_criteria_json"))
    return Goal.model_validate(data)


def _plan_from_row(row: Any) -> PlanRecord:
    data = dict(row)
    data["raw_plan"] = _json_load(data.pop("raw_plan_json"))
    return PlanRecord.model_validate(data)


def _task_from_row(row: Any, dependencies: Sequence[str]) -> Task:
    data = dict(row)
    data.pop("plan_id", None)
    data["acceptance_criteria"] = json.loads(data.pop("acceptance_criteria_json"))
    data["requested_tools"] = json.loads(data.pop("requested_tools_json"))
    data["depends_on"] = list(dependencies)
    return Task.model_validate(data)


def _run_from_row(row: Any) -> TaskRun:
    return TaskRun.model_validate(dict(row))


def _artifact_from_row(row: Any) -> Artifact:
    data = dict(row)
    data.pop("sha256", None)  # computed field; recomputed from content
    return Artifact.model_validate(data)


def _memory_from_row(row: Any) -> MemoryEntry:
    data = dict(row)
    data["tags"] = json.loads(data.pop("tags_json"))
    return MemoryEntry.model_validate(data)


def _validation_from_row(row: Any) -> ValidationRecord:
    data = dict(row)
    data["issues"] = json.loads(data.pop("issues_json"))
    return ValidationRecord.model_validate(data)


def _llm_call_from_row(row: Any) -> LLMCallRecord:
    data = dict(row)
    usage = {
        "input_tokens": data.pop("input_tokens"),
        "cached_input_tokens": data.pop("cached_input_tokens"),
        "output_tokens": data.pop("output_tokens"),
        "reasoning_tokens": data.pop("reasoning_tokens"),
    }
    data.pop("total_tokens")
    cost = {
        "api_cost_usd": data.pop("api_cost_usd"),
        "compute_cost_usd": data.pop("compute_cost_usd"),
        "currency": data.pop("currency"),
    }
    data.pop("total_cost_usd")
    data["usage"] = usage
    data["cost"] = cost
    data["price_snapshot"] = _json_load(data.pop("price_snapshot_json"))
    data["raw_usage"] = _json_load(data.pop("raw_usage_json"))
    return LLMCallRecord.model_validate(data)


def _reservation_from_row(row: Any) -> BudgetReservation:
    return BudgetReservation.model_validate(dict(row))


def _lease_from_row(row: Any) -> EngineLease:
    return EngineLease.model_validate(dict(row))


# ------------------------------------------------------------------ goals
_GOAL_COLUMNS = (
    "id, prompt, title, constraints_json, acceptance_criteria_json, priority, status, "
    "budget_usd, token_budget, allow_cloud_workers, execution_mode, api_call_budget, "
    "plan_version, pause_reason, "
    "cancel_requested, error_code, error_message, final_artifact_id, created_at, "
    "updated_at, finished_at"
)


def _goal_insert_params(goal: Goal) -> tuple[Any, ...]:
    return (
        goal.id,
        goal.prompt,
        goal.title,
        _json_dump(list(goal.constraints)),
        _json_dump(list(goal.acceptance_criteria)),
        goal.priority,
        goal.status.value,
        str(goal.budget_usd),
        goal.token_budget,
        int(goal.allow_cloud_workers),
        goal.execution_mode.value,
        goal.api_call_budget,
        goal.plan_version,
        goal.pause_reason,
        int(goal.cancel_requested),
        goal.error_code,
        goal.error_message,
        goal.final_artifact_id,
        _ts(goal.created_at),
        _ts(goal.updated_at),
        _ts(goal.finished_at),
    )


class GoalRepository:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def create(self, goal: Goal) -> Goal:
        params = _goal_insert_params(goal)
        await self._db.execute(
            f"INSERT INTO goals ({_GOAL_COLUMNS}) VALUES ({_placeholders(len(params))})",
            params,
        )
        return goal

    async def get(self, goal_id: str) -> Goal | None:
        row = await self._db.fetchone(
            f"SELECT {_GOAL_COLUMNS} FROM goals WHERE id = ?", (goal_id,)
        )
        return _goal_from_row(row) if row is not None else None

    async def list(
        self,
        statuses: Sequence[GoalStatus] | None = None,
        *,
        limit: int = 100,
        offset: int = 0,
        newest_first: bool = True,
    ) -> list[Goal]:
        if limit < 0 or offset < 0:
            raise ValueError("limit 与 offset 不能为负数")
        where = ""
        params: list[Any] = []
        if statuses is not None:
            values = _enum_values(statuses)
            if not values:
                return []
            where = f" WHERE status IN ({_placeholders(len(values))})"
            params.extend(values)
        order = "DESC" if newest_first else "ASC"
        params.extend([limit, offset])
        rows = await self._db.fetchall(
            f"SELECT {_GOAL_COLUMNS} FROM goals{where} "
            f"ORDER BY created_at {order}, id {order} LIMIT ? OFFSET ?",
            params,
        )
        return [_goal_from_row(row) for row in rows]

    async def save(self, goal: Goal) -> Goal:
        rowcount = await self._db.execute(
            "UPDATE goals SET prompt = ?, title = ?, constraints_json = ?, "
            "acceptance_criteria_json = ?, priority = ?, status = ?, budget_usd = ?, "
            "token_budget = ?, allow_cloud_workers = ?, execution_mode = ?, "
            "api_call_budget = ?, plan_version = ?, "
            "pause_reason = ?, cancel_requested = ?, error_code = ?, error_message = ?, "
            "final_artifact_id = ?, updated_at = ?, finished_at = ? WHERE id = ?",
            (
                goal.prompt,
                goal.title,
                _json_dump(list(goal.constraints)),
                _json_dump(list(goal.acceptance_criteria)),
                goal.priority,
                goal.status.value,
                str(goal.budget_usd),
                goal.token_budget,
                int(goal.allow_cloud_workers),
                goal.execution_mode.value,
                goal.api_call_budget,
                goal.plan_version,
                goal.pause_reason,
                int(goal.cancel_requested),
                goal.error_code,
                goal.error_message,
                goal.final_artifact_id,
                _ts(goal.updated_at),
                _ts(goal.finished_at),
                goal.id,
            ),
        )
        if rowcount == 0:
            raise NotFoundError(f"目标不存在: {goal.id}")
        return goal

    async def add_budget(
        self,
        goal_id: str,
        *,
        add_usd: Decimal = Decimal("0"),
        add_tokens: int = 0,
        now: datetime | None = None,
    ) -> Goal:
        if add_usd < 0 or add_tokens < 0:
            raise ValueError("追加预算不能为负数")
        async with self._db.transaction():
            goal = await self.get(goal_id)
            if goal is None:
                raise NotFoundError(f"目标不存在: {goal_id}")
            if goal.is_terminal:
                raise ConflictError(
                    f"目标 {goal_id} 已处于终态 {goal.status.value}，不能追加预算"
                )
            if add_usd == 0 and add_tokens == 0:
                return goal
            updated = goal.model_copy(
                update={
                    "budget_usd": goal.budget_usd + add_usd,
                    "token_budget": goal.token_budget + add_tokens,
                    "updated_at": now or utc_now(),
                }
            )
            await self.save(updated)
            return updated

    async def request_cancel(
        self, goal_id: str, *, now: datetime | None = None
    ) -> Goal:
        async with self._db.transaction():
            goal = await self.get(goal_id)
            if goal is None:
                raise NotFoundError(f"目标不存在: {goal_id}")
            if goal.is_terminal or goal.cancel_requested:
                return goal
            updated = goal.model_copy(
                update={"cancel_requested": True, "updated_at": now or utc_now()}
            )
            await self.save(updated)
            return updated


# ------------------------------------------------------------------ plans
_PLAN_COLUMNS = "id, goal_id, version, summary, model, raw_plan_json, created_at"


class PlanRepository:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def create(self, plan: PlanRecord) -> PlanRecord:
        await self._db.execute(
            f"INSERT INTO plans ({_PLAN_COLUMNS}) VALUES ({_placeholders(7)})",
            (
                plan.id,
                plan.goal_id,
                plan.version,
                plan.summary,
                plan.model,
                _json_dump(plan.raw_plan) if plan.raw_plan is not None else None,
                _ts(plan.created_at),
            ),
        )
        return plan

    async def get(self, plan_id: str) -> PlanRecord | None:
        row = await self._db.fetchone(
            f"SELECT {_PLAN_COLUMNS} FROM plans WHERE id = ?", (plan_id,)
        )
        return _plan_from_row(row) if row is not None else None

    async def latest_for_goal(self, goal_id: str) -> PlanRecord | None:
        row = await self._db.fetchone(
            f"SELECT {_PLAN_COLUMNS} FROM plans WHERE goal_id = ? "
            "ORDER BY version DESC LIMIT 1",
            (goal_id,),
        )
        return _plan_from_row(row) if row is not None else None

    async def list_for_goal(self, goal_id: str) -> list[PlanRecord]:
        rows = await self._db.fetchall(
            f"SELECT {_PLAN_COLUMNS} FROM plans WHERE goal_id = ? "
            "ORDER BY version ASC",
            (goal_id,),
        )
        return [_plan_from_row(row) for row in rows]


# ------------------------------------------------------------------ tasks
_TASK_COLUMNS = (
    "id, goal_id, plan_id, plan_key, title, description, acceptance_criteria_json, "
    "priority, complexity, output_format, requested_tools_json, status, attempts, "
    "max_attempts, next_run_at, validation_feedback, error_code, error_message, "
    "created_at, updated_at, completed_at"
)


def _task_insert_params(task: Task, plan_id: str | None) -> tuple[Any, ...]:
    return (
        task.id,
        task.goal_id,
        plan_id,
        task.plan_key,
        task.title,
        task.description,
        _json_dump(list(task.acceptance_criteria)),
        task.priority,
        task.complexity,
        task.output_format.value,
        _json_dump(list(task.requested_tools)),
        task.status.value,
        task.attempts,
        task.max_attempts,
        _ts(task.next_run_at),
        task.validation_feedback,
        task.error_code,
        task.error_message,
        _ts(task.created_at),
        _ts(task.updated_at),
        _ts(task.completed_at),
    )


class TaskRepository:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def create(self, task: Task, *, plan_id: str | None = None) -> Task:
        created = await self.create_many([task], plan_id=plan_id)
        return created[0]

    async def create_many(
        self, tasks: Sequence[Task], *, plan_id: str | None = None
    ) -> list[Task]:
        if not tasks:
            return []
        if len({task.goal_id for task in tasks}) != 1:
            raise ValueError("同一批创建的任务必须属于同一目标")
        async with self._db.transaction():
            for task in tasks:
                params = _task_insert_params(task, plan_id)
                await self._db.execute(
                    f"INSERT INTO tasks ({_TASK_COLUMNS}) "
                    f"VALUES ({_placeholders(len(params))})",
                    params,
                )
            await self._insert_dependencies(tasks)
        return list(tasks)

    async def _insert_dependencies(self, tasks: Sequence[Task]) -> None:
        params: list[tuple[str, str, int]] = []
        for task in tasks:
            for position, dependency in enumerate(task.depends_on):
                params.append((task.id, dependency, position))
        if params:
            await self._db.executemany(
                "INSERT INTO task_dependencies (task_id, depends_on_task_id, position) "
                "VALUES (?, ?, ?)",
                params,
            )

    async def _load_dependencies(
        self, task_ids: Sequence[str]
    ) -> dict[str, list[str]]:
        result: dict[str, list[str]] = {task_id: [] for task_id in task_ids}
        if not task_ids:
            return result
        rows = await self._db.fetchall(
            "SELECT task_id, depends_on_task_id FROM task_dependencies "
            f"WHERE task_id IN ({_placeholders(len(task_ids))}) "
            "ORDER BY task_id ASC, position ASC",
            list(task_ids),
        )
        for row in rows:
            result[row["task_id"]].append(row["depends_on_task_id"])
        return result

    async def get(self, task_id: str) -> Task | None:
        row = await self._db.fetchone(
            f"SELECT {_TASK_COLUMNS} FROM tasks WHERE id = ?", (task_id,)
        )
        if row is None:
            return None
        dependencies = await self._load_dependencies([task_id])
        return _task_from_row(row, dependencies[task_id])

    async def list_by_goal(
        self,
        goal_id: str,
        *,
        statuses: Sequence[TaskStatus] | None = None,
    ) -> list[Task]:
        where = "goal_id = ?"
        params: list[Any] = [goal_id]
        if statuses is not None:
            values = _enum_values(statuses)
            if not values:
                return []
            where += f" AND status IN ({_placeholders(len(values))})"
            params.extend(values)
        rows = await self._db.fetchall(
            f"SELECT {_TASK_COLUMNS} FROM tasks WHERE {where} ORDER BY rowid ASC",
            params,
        )
        if not rows:
            return []
        task_ids = [row["id"] for row in rows]
        dependencies = await self._load_dependencies(task_ids)
        return [_task_from_row(row, dependencies[row["id"]]) for row in rows]

    async def save(self, task: Task) -> Task:
        async with self._db.transaction():
            rowcount = await self._db.execute(
                "UPDATE tasks SET plan_key = ?, title = ?, description = ?, "
                "acceptance_criteria_json = ?, priority = ?, complexity = ?, "
                "output_format = ?, requested_tools_json = ?, status = ?, attempts = ?, "
                "max_attempts = ?, next_run_at = ?, validation_feedback = ?, "
                "error_code = ?, error_message = ?, updated_at = ?, completed_at = ? "
                "WHERE id = ?",
                (
                    task.plan_key,
                    task.title,
                    task.description,
                    _json_dump(list(task.acceptance_criteria)),
                    task.priority,
                    task.complexity,
                    task.output_format.value,
                    _json_dump(list(task.requested_tools)),
                    task.status.value,
                    task.attempts,
                    task.max_attempts,
                    _ts(task.next_run_at),
                    task.validation_feedback,
                    task.error_code,
                    task.error_message,
                    _ts(task.updated_at),
                    _ts(task.completed_at),
                    task.id,
                ),
            )
            if rowcount == 0:
                raise NotFoundError(f"任务不存在: {task.id}")
            await self._db.execute(
                "DELETE FROM task_dependencies WHERE task_id = ?", (task.id,)
            )
            await self._insert_dependencies([task])
        return task


# ------------------------------------------------------------------ worker runs
_RUN_COLUMNS = (
    "id, task_id, goal_id, worker_id, attempt_no, status, route, provider, model, "
    "started_at, heartbeat_at, finished_at, error_code, error_message"
)


def _run_insert_params(run: TaskRun) -> tuple[Any, ...]:
    return (
        run.id,
        run.task_id,
        run.goal_id,
        run.worker_id,
        run.attempt_no,
        run.status.value,
        run.route.value if run.route is not None else None,
        run.provider,
        run.model,
        _ts(run.started_at),
        _ts(run.heartbeat_at),
        _ts(run.finished_at),
        run.error_code,
        run.error_message,
    )


class RunRepository:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def create(self, run: TaskRun) -> TaskRun:
        params = _run_insert_params(run)
        await self._db.execute(
            f"INSERT INTO task_runs ({_RUN_COLUMNS}) "
            f"VALUES ({_placeholders(len(params))})",
            params,
        )
        return run

    async def get(self, run_id: str) -> TaskRun | None:
        row = await self._db.fetchone(
            f"SELECT {_RUN_COLUMNS} FROM task_runs WHERE id = ?", (run_id,)
        )
        return _run_from_row(row) if row is not None else None

    async def list_by_task(self, task_id: str) -> list[TaskRun]:
        rows = await self._db.fetchall(
            f"SELECT {_RUN_COLUMNS} FROM task_runs WHERE task_id = ? "
            "ORDER BY attempt_no ASC, rowid ASC",
            (task_id,),
        )
        return [_run_from_row(row) for row in rows]

    async def list_running(self, goal_id: str | None = None) -> list[TaskRun]:
        sql = f"SELECT {_RUN_COLUMNS} FROM task_runs WHERE status = ?"
        params: list[Any] = [RunStatus.RUNNING.value]
        if goal_id is not None:
            sql += " AND goal_id = ?"
            params.append(goal_id)
        sql += " ORDER BY started_at ASC, rowid ASC"
        rows = await self._db.fetchall(sql, params)
        return [_run_from_row(row) for row in rows]

    async def save(self, run: TaskRun) -> TaskRun:
        rowcount = await self._db.execute(
            "UPDATE task_runs SET status = ?, route = ?, provider = ?, model = ?, "
            "heartbeat_at = ?, finished_at = ?, error_code = ?, error_message = ? "
            "WHERE id = ?",
            (
                run.status.value,
                run.route.value if run.route is not None else None,
                run.provider,
                run.model,
                _ts(run.heartbeat_at),
                _ts(run.finished_at),
                run.error_code,
                run.error_message,
                run.id,
            ),
        )
        if rowcount == 0:
            raise NotFoundError(f"运行记录不存在: {run.id}")
        return run


# ------------------------------------------------------------------ artifacts
_ARTIFACT_COLUMNS = (
    "id, goal_id, task_id, run_id, kind, title, summary, media_type, status, content, "
    "sha256, created_at"
)


def _artifact_insert_params(artifact: Artifact) -> tuple[Any, ...]:
    return (
        artifact.id,
        artifact.goal_id,
        artifact.task_id,
        artifact.run_id,
        artifact.kind.value,
        artifact.title,
        artifact.summary,
        artifact.media_type,
        artifact.status.value,
        artifact.content,
        artifact.sha256,
        _ts(artifact.created_at),
    )


class ArtifactRepository:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def create(self, artifact: Artifact) -> Artifact:
        params = _artifact_insert_params(artifact)
        await self._db.execute(
            f"INSERT INTO artifacts ({_ARTIFACT_COLUMNS}) "
            f"VALUES ({_placeholders(len(params))})",
            params,
        )
        return artifact

    async def get(self, artifact_id: str) -> Artifact | None:
        row = await self._db.fetchone(
            f"SELECT {_ARTIFACT_COLUMNS} FROM artifacts WHERE id = ?", (artifact_id,)
        )
        return _artifact_from_row(row) if row is not None else None

    async def save(self, artifact: Artifact) -> Artifact:
        rowcount = await self._db.execute(
            "UPDATE artifacts SET title = ?, summary = ?, media_type = ?, status = ?, content = ?, "
            "sha256 = ? WHERE id = ?",
            (
                artifact.title,
                artifact.summary,
                artifact.media_type,
                artifact.status.value,
                artifact.content,
                artifact.sha256,
                artifact.id,
            ),
        )
        if rowcount == 0:
            raise NotFoundError(f"工件不存在: {artifact.id}")
        return artifact

    async def list_by_goal(
        self,
        goal_id: str,
        *,
        kind: ArtifactKind | None = None,
        statuses: Sequence[ArtifactStatus] | None = None,
    ) -> list[Artifact]:
        where = "goal_id = ?"
        params: list[Any] = [goal_id]
        if kind is not None:
            where += " AND kind = ?"
            params.append(kind.value)
        if statuses is not None:
            values = _enum_values(statuses)
            if not values:
                return []
            where += f" AND status IN ({_placeholders(len(values))})"
            params.extend(values)
        rows = await self._db.fetchall(
            f"SELECT {_ARTIFACT_COLUMNS} FROM artifacts WHERE {where} "
            "ORDER BY created_at ASC, rowid ASC",
            params,
        )
        return [_artifact_from_row(row) for row in rows]

    async def get_final(self, goal_id: str) -> Artifact | None:
        row = await self._db.fetchone(
            f"SELECT {_ARTIFACT_COLUMNS} FROM artifacts "
            "WHERE goal_id = ? AND kind = ? ORDER BY created_at DESC, rowid DESC LIMIT 1",
            (goal_id, ArtifactKind.FINAL.value),
        )
        return _artifact_from_row(row) if row is not None else None

    async def latest_for_task(
        self,
        task_id: str,
        *,
        status: ArtifactStatus | None = None,
        kind: ArtifactKind | None = None,
    ) -> Artifact | None:
        where = "task_id = ?"
        params: list[Any] = [task_id]
        if kind is not None:
            where += " AND kind = ?"
            params.append(kind.value)
        if status is not None:
            where += " AND status = ?"
            params.append(status.value)
        row = await self._db.fetchone(
            f"SELECT {_ARTIFACT_COLUMNS} FROM artifacts WHERE {where} "
            "ORDER BY created_at DESC, rowid DESC LIMIT 1",
            params,
        )
        return _artifact_from_row(row) if row is not None else None


# ------------------------------------------------------------------ shared memory
_MEMORY_COLUMNS = (
    "id, goal_id, task_id, kind, content, status, tags_json, created_at, verified_at"
)


def _memory_insert_params(entry: MemoryEntry) -> tuple[Any, ...]:
    return (
        entry.id,
        entry.goal_id,
        entry.task_id,
        entry.kind.value,
        entry.content,
        entry.status.value,
        _json_dump(list(entry.tags)),
        _ts(entry.created_at),
        _ts(entry.verified_at),
    )


class MemoryRepository:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def create(self, entry: MemoryEntry) -> MemoryEntry:
        params = _memory_insert_params(entry)
        await self._db.execute(
            f"INSERT INTO memory_entries ({_MEMORY_COLUMNS}) "
            f"VALUES ({_placeholders(len(params))})",
            params,
        )
        return entry

    async def create_many(self, entries: Sequence[MemoryEntry]) -> list[MemoryEntry]:
        if not entries:
            return []
        if len({entry.goal_id for entry in entries}) != 1:
            raise ValueError("同一批创建的共享记忆必须属于同一目标")
        async with self._db.transaction():
            for entry in entries:
                params = _memory_insert_params(entry)
                await self._db.execute(
                    f"INSERT INTO memory_entries ({_MEMORY_COLUMNS}) "
                    f"VALUES ({_placeholders(len(params))})",
                    params,
                )
        return list(entries)

    async def get(self, memory_id: str) -> MemoryEntry | None:
        row = await self._db.fetchone(
            f"SELECT {_MEMORY_COLUMNS} FROM memory_entries WHERE id = ?", (memory_id,)
        )
        return _memory_from_row(row) if row is not None else None

    async def save(self, entry: MemoryEntry) -> MemoryEntry:
        rowcount = await self._db.execute(
            "UPDATE memory_entries SET task_id = ?, kind = ?, content = ?, status = ?, "
            "tags_json = ?, verified_at = ? WHERE id = ?",
            (
                entry.task_id,
                entry.kind.value,
                entry.content,
                entry.status.value,
                _json_dump(list(entry.tags)),
                _ts(entry.verified_at),
                entry.id,
            ),
        )
        if rowcount == 0:
            raise NotFoundError(f"共享记忆不存在: {entry.id}")
        return entry

    async def list_by_goal(
        self,
        goal_id: str,
        *,
        statuses: Sequence[MemoryStatus] | None = None,
        kinds: Sequence[MemoryKind] | None = None,
    ) -> list[MemoryEntry]:
        where = "goal_id = ?"
        params: list[Any] = [goal_id]
        if statuses is not None:
            values = _enum_values(statuses)
            if not values:
                return []
            where += f" AND status IN ({_placeholders(len(values))})"
            params.extend(values)
        if kinds is not None:
            values = _enum_values(kinds)
            if not values:
                return []
            where += f" AND kind IN ({_placeholders(len(values))})"
            params.extend(values)
        rows = await self._db.fetchall(
            f"SELECT {_MEMORY_COLUMNS} FROM memory_entries WHERE {where} "
            "ORDER BY created_at ASC, rowid ASC",
            params,
        )
        return [_memory_from_row(row) for row in rows]


# ------------------------------------------------------------------ validations
_VALIDATION_COLUMNS = (
    "id, goal_id, task_id, run_id, artifact_id, attempt_no, validator, validator_name, "
    "verdict, score, issues_json, feedback, created_at"
)


def _validation_insert_params(record: ValidationRecord) -> tuple[Any, ...]:
    return (
        record.id,
        record.goal_id,
        record.task_id,
        record.run_id,
        record.artifact_id,
        record.attempt_no,
        record.validator.value,
        record.validator_name,
        record.verdict.value,
        record.score,
        _json_dump([issue.model_dump(mode="json") for issue in record.issues]),
        record.feedback,
        _ts(record.created_at),
    )


class ValidationRepository:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def create(self, record: ValidationRecord) -> ValidationRecord:
        params = _validation_insert_params(record)
        await self._db.execute(
            f"INSERT INTO validations ({_VALIDATION_COLUMNS}) "
            f"VALUES ({_placeholders(len(params))})",
            params,
        )
        return record

    async def get(self, validation_id: str) -> ValidationRecord | None:
        row = await self._db.fetchone(
            f"SELECT {_VALIDATION_COLUMNS} FROM validations WHERE id = ?",
            (validation_id,),
        )
        return _validation_from_row(row) if row is not None else None

    async def list_by_task(self, task_id: str) -> list[ValidationRecord]:
        rows = await self._db.fetchall(
            f"SELECT {_VALIDATION_COLUMNS} FROM validations WHERE task_id = ? "
            "ORDER BY created_at ASC, rowid ASC",
            (task_id,),
        )
        return [_validation_from_row(row) for row in rows]

    async def list_by_run(self, run_id: str) -> list[ValidationRecord]:
        rows = await self._db.fetchall(
            f"SELECT {_VALIDATION_COLUMNS} FROM validations WHERE run_id = ? "
            "ORDER BY created_at ASC, rowid ASC",
            (run_id,),
        )
        return [_validation_from_row(row) for row in rows]


# ------------------------------------------------------------------ LLM call ledger
_LLM_CALL_COLUMNS = (
    "id, goal_id, task_id, run_id, purpose, status, provider, model, input_tokens, "
    "cached_input_tokens, output_tokens, reasoning_tokens, total_tokens, api_cost_usd, "
    "compute_cost_usd, total_cost_usd, currency, price_snapshot_json, raw_usage_json, "
    "request_id, attempt_no, started_at, finished_at, duration_ms, error_code, error_message"
)


def _llm_call_insert_params(record: LLMCallRecord) -> tuple[Any, ...]:
    return (
        record.id,
        record.goal_id,
        record.task_id,
        record.run_id,
        record.purpose.value,
        record.status.value,
        record.provider,
        record.model,
        record.usage.input_tokens,
        record.usage.cached_input_tokens,
        record.usage.output_tokens,
        record.usage.reasoning_tokens,
        record.usage.total_tokens,
        str(record.cost.api_cost_usd),
        str(record.cost.compute_cost_usd),
        str(record.cost.total_cost_usd),
        record.cost.currency,
        _json_dump(record.price_snapshot) if record.price_snapshot is not None else None,
        _json_dump(record.raw_usage) if record.raw_usage is not None else None,
        record.request_id,
        record.attempt_no,
        _ts(record.started_at),
        _ts(record.finished_at),
        record.duration_ms,
        record.error_code,
        record.error_message,
    )


class LLMCallRepository:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def create(self, record: LLMCallRecord) -> LLMCallRecord:
        params = _llm_call_insert_params(record)
        await self._db.execute(
            f"INSERT INTO llm_calls ({_LLM_CALL_COLUMNS}) "
            f"VALUES ({_placeholders(len(params))})",
            params,
        )
        return record

    async def get(self, call_id: str) -> LLMCallRecord | None:
        row = await self._db.fetchone(
            f"SELECT {_LLM_CALL_COLUMNS} FROM llm_calls WHERE id = ?", (call_id,)
        )
        return _llm_call_from_row(row) if row is not None else None

    async def list_by_goal(
        self,
        goal_id: str,
        *,
        purposes: Sequence[LLMPurpose] | None = None,
        task_id: str | None = None,
        limit: int | None = None,
    ) -> list[LLMCallRecord]:
        where = "goal_id = ?"
        params: list[Any] = [goal_id]
        if purposes is not None:
            values = _enum_values(purposes)
            if not values:
                return []
            where += f" AND purpose IN ({_placeholders(len(values))})"
            params.extend(values)
        if task_id is not None:
            where += " AND task_id = ?"
            params.append(task_id)
        sql = (
            f"SELECT {_LLM_CALL_COLUMNS} FROM llm_calls WHERE {where} "
            "ORDER BY started_at ASC, rowid ASC"
        )
        if limit is not None:
            if limit < 0:
                raise ValueError("limit 不能为负数")
            sql += " LIMIT ?"
            params.append(limit)
        rows = await self._db.fetchall(sql, params)
        return [_llm_call_from_row(row) for row in rows]

    async def list_by_run(self, run_id: str) -> list[LLMCallRecord]:
        rows = await self._db.fetchall(
            f"SELECT {_LLM_CALL_COLUMNS} FROM llm_calls WHERE run_id = ? "
            "ORDER BY started_at ASC, rowid ASC",
            (run_id,),
        )
        return [_llm_call_from_row(row) for row in rows]


# ------------------------------------------------------------------ budget reservations
_RESERVATION_COLUMNS = (
    "id, goal_id, task_id, run_id, purpose, amount_usd, amount_tokens, status, "
    "llm_call_id, created_at, updated_at, expires_at"
)


def _reservation_params(reservation: BudgetReservation) -> tuple[Any, ...]:
    return (
        reservation.id,
        reservation.goal_id,
        reservation.task_id,
        reservation.run_id,
        reservation.purpose.value,
        str(reservation.amount_usd),
        reservation.amount_tokens,
        reservation.status.value,
        reservation.llm_call_id,
        _ts(reservation.created_at),
        _ts(reservation.updated_at),
        _ts(reservation.expires_at),
    )


class ReservationRepository:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def create(self, reservation: BudgetReservation) -> BudgetReservation:
        params = _reservation_params(reservation)
        await self._db.execute(
            f"INSERT INTO budget_reservations ({_RESERVATION_COLUMNS}) "
            f"VALUES ({_placeholders(len(params))})",
            params,
        )
        return reservation

    async def get(self, reservation_id: str) -> BudgetReservation | None:
        row = await self._db.fetchone(
            f"SELECT {_RESERVATION_COLUMNS} FROM budget_reservations WHERE id = ?",
            (reservation_id,),
        )
        return _reservation_from_row(row) if row is not None else None

    async def list_active(self, goal_id: str) -> list[BudgetReservation]:
        rows = await self._db.fetchall(
            f"SELECT {_RESERVATION_COLUMNS} FROM budget_reservations "
            "WHERE goal_id = ? AND status = ? ORDER BY created_at ASC, rowid ASC",
            (goal_id, ReservationStatus.ACTIVE.value),
        )
        return [_reservation_from_row(row) for row in rows]

    async def list_by_goal(
        self,
        goal_id: str,
        *,
        statuses: Sequence[ReservationStatus] | None = None,
    ) -> list[BudgetReservation]:
        where = "goal_id = ?"
        params: list[Any] = [goal_id]
        if statuses is not None:
            values = _enum_values(statuses)
            if not values:
                return []
            where += f" AND status IN ({_placeholders(len(values))})"
            params.extend(values)
        rows = await self._db.fetchall(
            f"SELECT {_RESERVATION_COLUMNS} FROM budget_reservations WHERE {where} "
            "ORDER BY created_at ASC, rowid ASC",
            params,
        )
        return [_reservation_from_row(row) for row in rows]

    async def _update(self, reservation: BudgetReservation) -> None:
        await self._db.execute(
            "UPDATE budget_reservations SET status = ?, llm_call_id = ?, updated_at = ? "
            "WHERE id = ?",
            (
                reservation.status.value,
                reservation.llm_call_id,
                _ts(reservation.updated_at),
                reservation.id,
            ),
        )

    async def settle(
        self,
        reservation_id: str,
        *,
        llm_call_id: str | None = None,
        now: datetime | None = None,
    ) -> BudgetReservation:
        async with self._db.transaction():
            reservation = await self.get(reservation_id)
            if reservation is None:
                raise NotFoundError(f"预算预留不存在: {reservation_id}")
            if reservation.status is not ReservationStatus.ACTIVE:
                raise ConflictError(
                    f"预算预留 {reservation_id} 当前状态为 {reservation.status.value}，"
                    "不能结算"
                )
            updated = reservation.model_copy(
                update={
                    "status": ReservationStatus.SETTLED,
                    "llm_call_id": llm_call_id
                    if llm_call_id is not None
                    else reservation.llm_call_id,
                    "updated_at": now or utc_now(),
                }
            )
            await self._update(updated)
            return updated

    async def release(
        self, reservation_id: str, *, now: datetime | None = None
    ) -> BudgetReservation:
        async with self._db.transaction():
            reservation = await self.get(reservation_id)
            if reservation is None:
                raise NotFoundError(f"预算预留不存在: {reservation_id}")
            if reservation.status is not ReservationStatus.ACTIVE:
                raise ConflictError(
                    f"预算预留 {reservation_id} 当前状态为 {reservation.status.value}，"
                    "不能释放"
                )
            updated = reservation.model_copy(
                update={
                    "status": ReservationStatus.RELEASED,
                    "updated_at": now or utc_now(),
                }
            )
            await self._update(updated)
            return updated

    async def release_expired(
        self, now: datetime | None = None
    ) -> list[BudgetReservation]:
        """Release every active reservation whose ``expires_at <= now``."""
        moment = now or utc_now()
        async with self._db.transaction():
            rows = await self._db.fetchall(
                f"SELECT {_RESERVATION_COLUMNS} FROM budget_reservations "
                "WHERE status = ? AND expires_at IS NOT NULL AND expires_at <= ? "
                "ORDER BY created_at ASC, rowid ASC",
                (ReservationStatus.ACTIVE.value, _ts(moment)),
            )
            released: list[BudgetReservation] = []
            for row in rows:
                reservation = _reservation_from_row(row)
                updated = reservation.model_copy(
                    update={
                        "status": ReservationStatus.RELEASED,
                        "updated_at": moment,
                    }
                )
                await self._update(updated)
                released.append(updated)
            return released


# ------------------------------------------------------------------ engine lease
class EngineLeaseRepository:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def get(self, name: str = "engine") -> EngineLease | None:
        row = await self._db.fetchone(
            "SELECT name, owner_id, acquired_at, heartbeat_at, expires_at "
            "FROM engine_leases WHERE name = ?",
            (name,),
        )
        return _lease_from_row(row) if row is not None else None

    async def acquire(
        self,
        owner_id: str,
        *,
        ttl_seconds: float,
        now: datetime | None = None,
        name: str = "engine",
    ) -> bool:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds 必须大于 0")
        moment = now or utc_now()
        expires_at = moment + timedelta(seconds=ttl_seconds)
        async with self._db.transaction():
            lease = await self.get(name)
            if (
                lease is not None
                and lease.owner_id != owner_id
                and lease.expires_at > moment
            ):
                return False
            same_active_owner = (
                lease is not None
                and lease.owner_id == owner_id
                and lease.expires_at > moment
            )
            acquired_at = lease.acquired_at if same_active_owner else moment  # type: ignore[union-attr]
            await self._db.execute(
                "INSERT INTO engine_leases "
                "(name, owner_id, acquired_at, heartbeat_at, expires_at) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(name) DO UPDATE SET owner_id = excluded.owner_id, "
                "acquired_at = excluded.acquired_at, heartbeat_at = excluded.heartbeat_at, "
                "expires_at = excluded.expires_at",
                (
                    name,
                    owner_id,
                    _ts(acquired_at),
                    _ts(moment),
                    _ts(expires_at),
                ),
            )
            return True

    async def renew(
        self,
        owner_id: str,
        *,
        ttl_seconds: float,
        now: datetime | None = None,
        name: str = "engine",
    ) -> bool:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds 必须大于 0")
        moment = now or utc_now()
        expires_at = moment + timedelta(seconds=ttl_seconds)
        async with self._db.transaction():
            lease = await self.get(name)
            if (
                lease is None
                or lease.owner_id != owner_id
                or lease.expires_at <= moment
            ):
                return False
            rowcount = await self._db.execute(
                "UPDATE engine_leases SET heartbeat_at = ?, expires_at = ? "
                "WHERE name = ? AND owner_id = ?",
                (_ts(moment), _ts(expires_at), name, owner_id),
            )
            return rowcount > 0

    async def release(self, owner_id: str, *, name: str = "engine") -> bool:
        rowcount = await self._db.execute(
            "DELETE FROM engine_leases WHERE name = ? AND owner_id = ?",
            (name, owner_id),
        )
        return rowcount > 0


__all__ = [
    "PlanRecord",
    "ReservationStatus",
    "BudgetReservation",
    "EngineLease",
    "GoalRepository",
    "PlanRepository",
    "TaskRepository",
    "RunRepository",
    "ArtifactRepository",
    "MemoryRepository",
    "ValidationRepository",
    "LLMCallRepository",
    "ReservationRepository",
    "EngineLeaseRepository",
]
