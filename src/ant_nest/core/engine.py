"""Asynchronous orchestration engine with pause/resume/cancel support.

Flow: Queen plan -> persist DAG -> dynamic worker dispatch (priority + aging,
local/cloud routing, concurrency caps) -> contract check + Queen review ->
bounded retries -> Queen synthesis -> final artifact + Markdown export.

Budget exhaustion pauses the goal (``GoalStatus.PAUSED``) while preserving
resumable task state: worker attempts blocked before any model call are rolled
back, in-flight attempts are recovered, and drafts whose Queen review was
budget-blocked stay ``VALIDATING`` for validation-only recovery on resume.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Sequence
from uuid import uuid4

from ant_nest.config import Settings
from ant_nest.context.cache import CacheDescriptor, TaskResultCache
from ant_nest.context.shared import materialize_shared_artifact
from ant_nest.core.adaptive import AdaptiveConcurrency
from ant_nest.core.control import cancel_goal
from ant_nest.core.fast_path import should_use_direct_fast_path
from ant_nest.core.local_synthesis import merge_accepted_artifacts
from ant_nest.core.progress import LiveStatus, ProgressCallback, ProgressEvent
from ant_nest.errors import (
    AuthenticationError,
    BudgetExceededError,
    InsufficientBalanceError,
    LeaseError,
    NotFoundError,
    OutputParseError,
    TaskTimeoutError,
)
from ant_nest.logging_setup import get_logger
from ant_nest.plugins import PluginManager
from ant_nest.providers.router import ModelRoute, ModelRouter
from ant_nest.quality_gate import assess_worker_output
from ant_nest.queen import Queen
from ant_nest.resources import ResourceGuard
from ant_nest.schemas import (
    Artifact, ArtifactKind, ArtifactStatus, ExecutionMode, Goal, GoalCreate, GoalStatus, MemoryEntry,
    MemoryKind, MemoryStatus, OutputFormat, PlanDraft, RunStatus, Task, TaskRun, TaskSpec,
    TaskStatus, ValidationIssue, ValidationRecord, ValidationResult, ValidatorKind,
    utc_now,
)
from ant_nest.storage import (
    ArtifactRepository, Database, EngineLeaseRepository, GoalRepository, MemoryRepository,
    PlanRecord, PlanRepository, RunRepository, TaskRepository, ValidationRepository,
)
from ant_nest.workers.executor import WorkerExecutor

_PERMANENT_TYPES = (AuthenticationError, InsufficientBalanceError)
_PERMANENT_CODES = frozenset(
    {"provider_auth_error", "provider_insufficient_balance", "config_error", "policy_denied"}
)


def _memory_key(text: str) -> str:
    """Exact-dedup key: collapse whitespace without changing the stored text."""
    return " ".join(text.split())


@dataclass(frozen=True, slots=True)
class RunResult:
    goal: Goal
    final_path: Path | None
    task_count: int
    completed_tasks: int
    failed_tasks: int


class NestEngine:
    """Asynchronous engine for ANT NEST goals."""

    def __init__(
        self, *, settings: Settings, db: Database, queen: Queen,
        worker_executor: WorkerExecutor, router: ModelRouter,
        resource_guard: ResourceGuard | None = None,
        plugin_manager: PluginManager | None = None,
        progress: ProgressCallback | None = None,
    ) -> None:
        self._settings = settings
        self._db = db
        self._queen = queen
        self._worker_executor = worker_executor
        self._router = router
        self._resource_guard = resource_guard
        self._adaptive = (
            AdaptiveConcurrency(settings, resource_guard)
            if resource_guard is not None
            else None
        )
        self._plugin_manager = plugin_manager
        self._progress = progress
        self._goals = GoalRepository(db)
        self._plans = PlanRepository(db)
        self._tasks = TaskRepository(db)
        self._runs = RunRepository(db)
        self._artifacts = ArtifactRepository(db)
        self._memory = MemoryRepository(db)
        self._validations = ValidationRepository(db)
        self._leases = EngineLeaseRepository(db)
        self._task_cache = TaskResultCache(settings, db) if settings.task_cache_enabled else None
        self._cache_hits = 0
        self._cache_misses = 0
        self._cache_stores = 0
        self._logger = get_logger("engine")
        self._pause_requests: dict[str, str] = {}
        self._lease_lost = asyncio.Event()

    # ------------------------------------------------------------------ public API
    async def run_goal(self, goal_create: GoalCreate) -> RunResult:
        async with self._lease_session():
            settings = self._settings
            settings.ensure_runtime_dirs()
            goal = Goal.from_create(
                goal_create,
                default_budget_usd=settings.default_budget_usd,
                default_token_budget=settings.default_token_budget,
                default_allow_cloud_workers=settings.allow_cloud_workers,
                default_execution_mode=(
                    goal_create.execution_mode or settings.execution_mode
                ),
                default_api_call_budget=settings.api_call_budget_for_mode(
                    goal_create.execution_mode or settings.execution_mode
                ),
            )
            await self._goals.create(goal)
            self._log("goal.created", goal=goal)
            await self._emit_status(goal, LiveStatus.QUEUED, "目标已排队")
            return await self._drive(goal)

    async def resume_goal(
        self, goal_id: str, *, add_budget_usd: Decimal = Decimal("0"),
        add_budget_tokens: int = 0, set_budget_usd: Decimal | None = None,
        set_token_budget: int | None = None,
        add_api_calls: int = 0, set_api_call_budget: int | None = None,
    ) -> RunResult:
        if add_budget_usd < 0 or add_budget_tokens < 0 or add_api_calls < 0:
            raise ValueError("追加预算不能为负数")
        if set_budget_usd is not None and set_budget_usd < 0:
            raise ValueError("美元预算不能为负数")
        if set_token_budget is not None and set_token_budget < 0:
            raise ValueError("Token 预算不能为负数")
        if set_api_call_budget is not None and set_api_call_budget < 0:
            raise ValueError("API 调用预算不能为负数")
        goal = await self._goals.get(goal_id)
        if goal is None:
            raise NotFoundError(f"目标不存在: {goal_id}")
        if goal.is_terminal:
            return await self._result(goal, final_path=self._final_path(goal))
        async with self._lease_session():
            goal = await self._goals.get(goal_id) or goal
            if goal.is_terminal:
                return await self._result(goal, final_path=self._final_path(goal))
            if add_budget_usd or add_budget_tokens:
                goal = await self._goals.add_budget(
                    goal_id, add_usd=add_budget_usd, add_tokens=add_budget_tokens
                )
            updates: dict[str, Any] = {}
            if set_budget_usd is not None:
                updates["budget_usd"] = set_budget_usd
            if set_token_budget is not None:
                updates["token_budget"] = set_token_budget
            if add_api_calls:
                updates["api_call_budget"] = goal.api_call_budget + add_api_calls
            if set_api_call_budget is not None:
                updates["api_call_budget"] = set_api_call_budget
            if updates:
                updates["updated_at"] = utc_now()
                goal = await self._goals.save(goal.model_copy(update=updates))
            self._log("goal.resume_requested", goal=goal,
                      extra={"add_budget_usd": str(add_budget_usd), "add_budget_tokens": add_budget_tokens})
            goal = await self._prepare_resume(goal)
            if goal.is_terminal:
                return await self._result(goal, final_path=self._final_path(goal))
            await self._emit_status(goal, LiveStatus.QUEUED, "目标恢复排队中")
            return await self._drive(goal)

    # ------------------------------------------------------------------ lease/heartbeat
    @asynccontextmanager
    async def _lease_session(self) -> AsyncIterator[None]:
        owner_id = f"engine-{os.getpid()}-{uuid4().hex[:12]}"
        ttl = self._settings.engine_lease_ttl_seconds
        acquired = await self._leases.acquire(owner_id, ttl_seconds=ttl)
        if not acquired:
            holder = await self._leases.get()
            holder_id = holder.owner_id if holder is not None else "unknown"
            raise LeaseError(
                f"另一个 ANT NEST 引擎实例正在使用该数据库（owner={holder_id}）；"
                f"请等待其结束，或待租约在 {ttl} 秒内过期后重试。"
            )
        self._lease_lost = asyncio.Event()
        self._logger.info(
            "engine.lease_acquired",
            extra={
                "event": "engine.lease_acquired",
                "owner_id": owner_id,
                "ttl_seconds": ttl,
            },
        )
        heartbeat = asyncio.create_task(
            self._lease_heartbeat(owner_id), name=f"lease-heartbeat-{owner_id}"
        )
        try:
            yield
        finally:
            heartbeat.cancel()
            await asyncio.gather(heartbeat, return_exceptions=True)
            try:
                released = await self._leases.release(owner_id)
                self._logger.info(
                    "engine.lease_released",
                    extra={
                        "event": "engine.lease_released",
                        "owner_id": owner_id,
                        "released": released,
                    },
                )
            except Exception as exc:  # noqa: BLE001 - never hide the original error
                self._logger.warning(
                    "engine.lease_release_failed",
                    extra={
                        "event": "engine.lease_release_failed",
                        "owner_id": owner_id,
                        "error_type": type(exc).__name__,
                    },
                )

    async def _lease_heartbeat(self, owner_id: str) -> None:
        interval = self._settings.heartbeat_interval_seconds
        ttl = self._settings.engine_lease_ttl_seconds
        while True:
            await asyncio.sleep(interval)
            try:
                renewed = await self._leases.renew(owner_id, ttl_seconds=ttl)
            except Exception as exc:  # noqa: BLE001 - keep running through transient errors
                self._logger.warning(
                    "engine.lease_renew_failed",
                    extra={
                        "event": "engine.lease_renew_failed",
                        "owner_id": owner_id,
                        "error_type": type(exc).__name__,
                    },
                )
                continue
            if not renewed:
                self._lease_lost.set()
                self._logger.warning(
                    "engine.lease_lost",
                    extra={"event": "engine.lease_lost", "owner_id": owner_id},
                )
                return
            self._logger.debug(
                "engine.lease_renewed", extra={"event": "engine.lease_renewed", "owner_id": owner_id}
            )

    # ------------------------------------------------------------------ lifecycle
    async def _prepare_resume(self, goal: Goal) -> Goal:
        latest = await self._goals.get(goal.id) or goal
        if latest.is_terminal:
            return latest
        if latest.cancel_requested or latest.status is GoalStatus.CANCELLED:
            return await self._finalize_cancel(latest)
        await self._recover_running_tasks(latest.id)
        return latest

    async def _drive(self, goal: Goal) -> RunResult:
        settings = self._settings
        settings.ensure_runtime_dirs()
        latest = await self._goals.get(goal.id) or goal
        if latest.is_terminal:
            return await self._result(latest, final_path=self._final_path(latest))
        if latest.cancel_requested or latest.status is GoalStatus.CANCELLED:
            return await self._result(await self._finalize_cancel(latest))
        if not self._router.can_route(allow_cloud=latest.allow_cloud_workers):
            return await self._fail(
                latest, "no_worker_route",
                "没有可用的工蚁路线：请配置并启动 Ollama 本地模型，或允许云端工蚁并设置 DEEPSEEK_API_KEY。",
            )

        tasks = await self._tasks.list_by_goal(latest.id)
        if not tasks:
            if self._can_use_direct_fast_path(latest):
                return await self._run_direct_fast_path(latest)
            if latest.status is not GoalStatus.PLANNING or latest.pause_reason or latest.error_code:
                latest = latest.model_copy(update={
                    "status": GoalStatus.PLANNING, "pause_reason": None, "error_code": None,
                    "error_message": None, "updated_at": utc_now(),
                })
                await self._goals.save(latest)
                self._log("goal.resumed", goal=latest)
            if (
                latest.execution_mode is ExecutionMode.BALANCED
                and not self._available_tool_names()
            ):
                # BALANCED avoids a cloud planner call: one local task carries
                # the goal, then deterministic Python validation/merge runs.
                draft = self._balanced_single_plan(latest)
                self._log("plan.local_single", goal=latest, extra={"task_count": 1})
            else:
                await self._emit_status(latest, LiveStatus.PLANNING, "蚁后正在规划")
                self._log("queen.plan.started", goal=latest)
                try:
                    draft = await self._queen.plan(latest, available_tools=self._available_tool_names())
                except BudgetExceededError as exc:
                    return await self._result(await self._pause_goal(latest, self._message(exc), stage="规划"))
                except Exception as exc:  # noqa: BLE001
                    return await self._fail(latest, self._code(exc), f"蚁后规划失败：{self._message(exc)}")
                check = await self._goals.get(latest.id) or latest
                if check.cancel_requested or check.status is GoalStatus.CANCELLED:
                    return await self._result(await self._finalize_cancel(check))
                self._log("queen.plan.completed", goal=latest, extra={"task_count": len(draft.tasks)})
            try:
                latest = await self._persist_plan(latest, draft)
            except Exception as exc:  # noqa: BLE001
                return await self._fail(latest, self._code(exc), f"计划持久化失败：{self._message(exc)}")
        elif latest.status is not GoalStatus.RUNNING or latest.pause_reason or latest.error_code:
            latest = latest.model_copy(update={
                "status": GoalStatus.RUNNING, "pause_reason": None, "error_code": None,
                "error_message": None, "updated_at": utc_now(),
            })
            await self._goals.save(latest)
            self._log("goal.resumed", goal=latest)

        await self._emit_status(latest, LiveStatus.RUNNING, "工蚁开始执行")
        latest = await self._validate_pending(latest)
        if latest.status is not GoalStatus.RUNNING:
            return await self._result(latest, final_path=self._final_path(latest))

        latest = await self._schedule(latest)
        if latest.status is not GoalStatus.RUNNING:
            return await self._result(latest, final_path=self._final_path(latest))

        latest = await self._goals.get(latest.id) or latest
        if latest.cancel_requested or latest.status is GoalStatus.CANCELLED:
            return await self._result(await self._finalize_cancel(latest))
        if latest.status is not GoalStatus.RUNNING:
            return await self._result(latest)

        now = utc_now()
        latest = latest.model_copy(update={"status": GoalStatus.FINALIZING, "updated_at": now})
        await self._goals.save(latest)
        try:
            tasks = await self._tasks.list_by_goal(latest.id)
            accepted = await self._artifacts.list_by_goal(
                latest.id, kind=ArtifactKind.TASK_OUTPUT, statuses=[ArtifactStatus.ACCEPTED]
            )
            if latest.execution_mode in {ExecutionMode.BALANCED, ExecutionMode.DEEP}:
                content = merge_accepted_artifacts(latest, tasks, accepted)
                self._log(
                    "synthesis.local_merge", goal=latest,
                    extra={"task_count": len(accepted)},
                )
                review_final = getattr(self._queen, "review_final", None)
                if (
                    latest.execution_mode is ExecutionMode.DEEP
                    and len(accepted) > 1
                    and callable(review_final)
                ):
                    await self._emit_status(
                        latest, LiveStatus.REVIEWING, "蚁后正在检查最终合并成果"
                    )
                    final_check = await review_final(latest, content)
                    self._log(
                        "synthesis.final_check", goal=latest,
                        extra={"approved": final_check.approved, "score": final_check.score},
                    )
                    if not final_check.approved:
                        await self._emit_status(
                            latest, LiveStatus.RUNNING, "合并成果存在关键问题，蚁后正在修复"
                        )
                        delta = self._delta_callback(latest)
                        if delta is None:
                            content = await self._queen.synthesize(latest, tasks, accepted)
                        else:
                            content = await self._queen.synthesize(
                                latest, tasks, accepted, on_delta=delta
                            )
            elif (
                settings.single_task_fast_synthesis
                and len(tasks) == 1
                and len(accepted) == 1
                and accepted[0].content.strip()
            ):
                # The accepted artifact is already the reviewed deliverable. Re-running
                # a second DeepSeek call here only adds latency and input tokens.
                content = accepted[0].content.strip()
                self._log("synthesis.fast_path", goal=latest, extra={"task_count": 1})
            else:
                await self._emit_status(latest, LiveStatus.RUNNING, "蚁后正在生成最终答案")
                delta = self._delta_callback(latest)
                if delta is None:
                    content = await self._queen.synthesize(latest, tasks, accepted)
                else:
                    content = await self._queen.synthesize(
                        latest, tasks, accepted, on_delta=delta
                    )
        except BudgetExceededError as exc:
            return await self._result(await self._pause_goal(latest, self._message(exc), stage="综合"))
        except Exception as exc:  # noqa: BLE001
            return await self._fail(latest, self._code(exc), f"最终综合失败：{self._message(exc)}")

        incomplete = [
            task for task in tasks
            if task.status in {TaskStatus.FAILED, TaskStatus.CANCELLED}
        ]
        if settings.allow_partial_results and incomplete and content:
            labels = "、".join(f"「{self._label(task)}」" for task in incomplete[:10])
            content += (
                "\n\n---\n\n> 部分交付：以下任务未完成，以上仅包含已通过验收的成果："
                f"{labels}{' 等' if len(incomplete) > 10 else ''}。"
            )
            self._log(
                "partial_results.delivered", goal=latest,
                extra={"incomplete_tasks": len(incomplete)},
            )

        check = await self._goals.get(latest.id) or latest
        if check.cancel_requested or check.status is GoalStatus.CANCELLED:
            return await self._result(await self._finalize_cancel(check))

        return await self._complete_with_final(latest, content)

    def _can_use_direct_fast_path(self, goal: Goal) -> bool:
        if goal.execution_mode is ExecutionMode.FAST:
            return callable(getattr(self._queen, "answer_direct", None))
        return callable(getattr(self._queen, "answer_direct", None)) and should_use_direct_fast_path(
            goal, settings=self._settings, available_tools=self._available_tool_names()
        )

    @staticmethod
    def _balanced_single_plan(goal: Goal) -> PlanDraft:
        description = goal.prompt if len(goal.prompt) <= 3900 else goal.prompt[:3880] + "\n...[完整目标见用户消息]"
        criteria = list(goal.acceptance_criteria)[:8] or [
            "完整、准确完成用户目标，给出可交付结果，不遗漏关键要求"
        ]
        return PlanDraft(
            summary="BALANCED：单任务本地优先，无云端规划",
            tasks=[TaskSpec(
                key="T1",
                title=goal.title,
                description=description,
                acceptance_criteria=criteria,
                priority=goal.priority,
                complexity=2,
                output_format=OutputFormat.MARKDOWN,
            )],
        )

    async def _run_direct_fast_path(self, goal: Goal) -> RunResult:
        now = utc_now()
        latest = goal.model_copy(update={
            "status": GoalStatus.FINALIZING, "pause_reason": None, "error_code": None,
            "error_message": None, "updated_at": now,
        })
        await self._goals.save(latest)
        self._log("fast_path.started", goal=latest)
        await self._emit_status(latest, LiveStatus.RUNNING, "快速回答模式：蚁后直接回答")
        try:
            delta = self._delta_callback(latest)
            if delta is None:
                content = await self._queen.answer_direct(latest)
            else:
                content = await self._queen.answer_direct(latest, on_delta=delta)
        except BudgetExceededError as exc:
            return await self._result(
                await self._pause_goal(latest, self._message(exc), stage="快速回答")
            )
        except Exception as exc:  # noqa: BLE001
            return await self._fail(latest, self._code(exc), f"快速回答失败：{self._message(exc)}")
        check = await self._goals.get(latest.id) or latest
        if check.cancel_requested or check.status is GoalStatus.CANCELLED:
            return await self._result(await self._finalize_cancel(check))
        self._log("fast_path.completed", goal=latest)
        return await self._complete_with_final(latest, content)

    async def _complete_with_final(self, goal: Goal, content: str) -> RunResult:
        settings = self._settings
        now = utc_now()
        final = Artifact(
            goal_id=goal.id, kind=ArtifactKind.FINAL, title=f"{goal.title[:280]} - 最终交付物",
            status=ArtifactStatus.FINAL, content=content, created_at=now,
        )
        final_path = settings.outputs_dir / goal.id / "final.md"
        try:
            await self._artifacts.create(final)
            final_path.parent.mkdir(parents=True, exist_ok=True)
            final_path.write_text(content, encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            return await self._fail(goal, "export_failed", f"最终交付物写入失败：{exc}")

        latest = goal.model_copy(update={
            "status": GoalStatus.COMPLETED, "final_artifact_id": final.id, "error_code": None,
            "error_message": None, "pause_reason": None, "updated_at": now, "finished_at": now,
        })
        await self._goals.save(latest)
        self._log("goal.completed", goal=latest, extra={"artifact_id": final.id, "final_path": str(final_path)})
        await self._emit_status(latest, LiveStatus.COMPLETED, "最终答案已完成并通过验收")
        return await self._result(latest, final_path=final_path)

    async def _persist_plan(self, goal: Goal, draft: PlanDraft) -> Goal:
        spec_by_key = draft.task_by_key()
        created = {
            spec.key: Task.from_spec(spec, goal_id=goal.id, max_attempts=self._settings.max_task_attempts)
            for spec in draft.tasks
        }
        ordered: list[Task] = []
        for key in draft.topological_order():
            deps = [created[dep].id for dep in spec_by_key[key].depends_on]
            task = created[key]
            if deps:
                task = task.model_copy(update={"depends_on": deps})
                created[key] = task
            ordered.append(task)
        now = utc_now()
        async with self._db.transaction():
            plan = await self._plans.create(PlanRecord(
                goal_id=goal.id, version=1, summary=draft.summary,
                model=self._settings.queen_model, raw_plan=draft.model_dump(mode="json"),
            ))
            await self._tasks.create_many(ordered, plan_id=plan.id)
            running = goal.model_copy(update={"status": GoalStatus.RUNNING, "plan_version": 1, "updated_at": now})
            await self._goals.save(running)
        self._log("plan.persisted", goal=running, extra={"task_count": len(ordered)})
        return running

    # ------------------------------------------------------------------ validation recovery
    async def _validate_pending(self, goal: Goal) -> Goal:
        while True:
            tasks = await self._tasks.list_by_goal(goal.id)
            pending = [t for t in tasks if t.status is TaskStatus.VALIDATING]
            if not pending:
                return (await self._goals.get(goal.id)) or goal
            task = pending[0]
            draft = await self._artifacts.latest_for_task(
                task.id, status=ArtifactStatus.DRAFT, kind=ArtifactKind.TASK_OUTPUT
            )
            if draft is None or draft.run_id is None:
                await self._tasks.save(task.model_copy(update={
                    "status": TaskStatus.READY, "attempts": max(0, task.attempts - 1),
                    "updated_at": utc_now(), "next_run_at": None,
                    "error_code": None, "error_message": None,
                }))
                continue
            run = await self._runs.get(draft.run_id)
            contract_failure = self._contract_validation(task, draft)
            if contract_failure is not None:
                result, validator, validator_name = contract_failure, ValidatorKind.CONTRACT, "contract"
            else:
                plugin_rejection = await self._run_plugin_validators(
                    goal=goal, task=task, run=run, draft=draft
                )
                if plugin_rejection is not None:
                    await self._apply_validation(
                        goal=goal, task=task, run=run, draft=draft, result=plugin_rejection
                    )
                    continue
                try:
                    result, validator, validator_name = await self._review_draft(
                        goal=goal, task=task, draft=draft
                    )
                except BudgetExceededError as exc:
                    return await self._pause_goal(goal, self._message(exc), stage="验收")
                except Exception as exc:  # noqa: BLE001
                    if run is not None:
                        await self._handle_task_exception(goal=goal, task=task, run=run, exc=exc)
                    else:
                        await self._tasks.save(task.model_copy(update={
                            "status": TaskStatus.FAILED, "updated_at": utc_now(), "completed_at": utc_now(),
                            "error_code": self._code(exc), "error_message": self._message(exc),
                        }))
                    continue
            record = ValidationRecord.from_result(
                result, goal_id=goal.id, task_id=task.id, run_id=draft.run_id,
                artifact_id=draft.id, attempt_no=run.attempt_no if run is not None else max(1, task.attempts),
                validator=validator, validator_name=validator_name,
            )
            await self._validations.create(record)
            await self._apply_validation(goal=goal, task=task, run=run, draft=draft, result=result)

    # ------------------------------------------------------------------ scheduling
    async def _schedule(self, goal: Goal) -> Goal:
        settings = self._settings
        active: dict[str, asyncio.Task[None]] = {}
        routes: dict[str, ModelRoute] = {}
        worker_busy: dict[str, ModelRoute] = {}
        validation_slots = asyncio.Semaphore(settings.max_workers)
        slot_released = asyncio.Event()

        def release_worker(task_id: str) -> None:
            if worker_busy.pop(task_id, None) is not None:
                slot_released.set()

        try:
            while True:
                if self._lease_lost.is_set():
                    raise LeaseError("引擎租约已丢失，停止继续执行目标")
                current = await self._goals.get(goal.id) or goal
                if current.cancel_requested or current.status is GoalStatus.CANCELLED:
                    await self._cancel_active(active, routes)
                    return await cancel_goal(self._db, goal.id)
                if current.is_terminal:
                    await self._cancel_active(active, routes)
                    return current
                if goal.id in self._pause_requests:
                    await self._cancel_active(active, routes)
                    message = self._pause_requests.pop(goal.id)
                    await self._recover_running_tasks(goal.id)
                    return await self._pause_goal(current, message)
                goal = current

                tasks = await self._tasks.list_by_goal(goal.id)
                if not tasks:
                    return await self._mark_failed(goal, "empty_plan", "计划中没有任何任务。")
                failed_tasks = [t for t in tasks if t.status is TaskStatus.FAILED]
                if failed_tasks and not settings.allow_partial_results:
                    failed = failed_tasks[0]
                    await self._cancel_active(active, routes)
                    await self._cancel_unfinished(goal.id, exclude=failed.id)
                    msg = f"任务「{self._label(failed)}」失败：{failed.error_message or failed.error_code or '未知错误'}"
                    return await self._mark_failed(goal, failed.error_code or "task_failed", msg)
                if failed_tasks and settings.allow_partial_results:
                    if await self._cancel_blocked_descendants(goal, tasks):
                        tasks = await self._tasks.list_by_goal(goal.id)
                    terminal_statuses = {
                        TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED,
                    }
                    if all(t.status in terminal_statuses for t in tasks):
                        if any(t.status is TaskStatus.COMPLETED for t in tasks):
                            return (await self._goals.get(goal.id)) or goal
                        failed = failed_tasks[0]
                        msg = (
                            f"任务「{self._label(failed)}」失败："
                            f"{failed.error_message or failed.error_code or '未知错误'}"
                        )
                        return await self._mark_failed(
                            goal, failed.error_code or "task_failed", msg
                        )
                if all(t.status is TaskStatus.COMPLETED for t in tasks):
                    return (await self._goals.get(goal.id)) or goal

                now = utc_now()
                status_by_id = {t.id: t.status for t in tasks}
                for task in tasks:
                    if task.status is TaskStatus.PENDING and all(
                        status_by_id.get(dep) is TaskStatus.COMPLETED for dep in task.depends_on
                    ):
                        await self._tasks.save(task.model_copy(update={"status": TaskStatus.READY, "updated_at": now}))
                        status_by_id[task.id] = TaskStatus.READY
                    elif task.status is TaskStatus.RETRY_WAIT and (
                        task.next_run_at is None or task.next_run_at <= now
                    ):
                        await self._tasks.save(task.model_copy(update={
                            "status": TaskStatus.READY, "updated_at": now, "next_run_at": None,
                        }))
                        status_by_id[task.id] = TaskStatus.READY

                tasks = await self._tasks.list_by_goal(goal.id)
                now = utc_now()
                local_busy = sum(1 for r in worker_busy.values() if r.is_local)
                cloud_busy = len(worker_busy) - local_busy
                ready = [t for t in tasks if t.status is TaskStatus.READY and t.id not in active]
                ready.sort(key=lambda t: (-self._effective_priority(t, now), t.created_at, t.id))

                dispatched = False
                retry_loop = False
                resource_blocked = False
                logged_denials: set[str] = set()
                for ready_index, task in enumerate(ready):
                    if len(worker_busy) >= settings.max_workers:
                        break
                    route = self._router.select(
                        complexity=task.complexity, allow_cloud=goal.allow_cloud_workers,
                        local_busy=local_busy, cloud_busy=cloud_busy,
                        prefer_local_wait=goal.execution_mode in {
                            ExecutionMode.BALANCED, ExecutionMode.DEEP,
                        },
                    )
                    if route is None:
                        continue
                    if route.is_local and self._adaptive is not None:
                        capacity = await self._adaptive.local_capacity(
                            tier=route.tier,
                            model=route.model,
                            local_busy=local_busy,
                            waiting_tasks=len(ready) - ready_index,
                        )
                        if not capacity.allowed or local_busy >= capacity.limit:
                            reason_code = (
                                capacity.reason_code
                                if not capacity.allowed
                                else "adaptive_limit"
                            )
                            if reason_code not in logged_denials:
                                logged_denials.add(reason_code)
                                extra: dict[str, Any] = {
                                    "tier": route.tier.value,
                                    "reason_code": reason_code,
                                    "reason": capacity.reason,
                                }
                                if capacity.snapshot is not None:
                                    extra["cpu_percent"] = capacity.snapshot.cpu_percent
                                    extra["available_ram_mb"] = round(
                                        capacity.snapshot.available_ram_mb, 1
                                    )
                                    extra["gpu_free_vram_mb"] = capacity.snapshot.gpu_free_vram_mb
                                    extra["gpu_utilization_percent"] = (
                                        capacity.snapshot.gpu_utilization_percent
                                    )
                                    extra["effective_local_limit"] = capacity.limit
                                self._log("resource.denied", goal=goal, task=task, extra=extra)
                            fallback = self._router.select(
                                complexity=task.complexity, allow_cloud=goal.allow_cloud_workers,
                                local_busy=settings.max_local_workers, cloud_busy=cloud_busy,
                            )
                            if fallback is None or fallback.is_local:
                                resource_blocked = True
                                continue
                            route = fallback
                    if task.attempts >= task.max_attempts:
                        await self._tasks.save(task.model_copy(update={
                            "status": TaskStatus.FAILED, "updated_at": now, "completed_at": now,
                            "error_code": "attempts_exhausted", "error_message": "任务尝试次数已用尽。",
                        }))
                        retry_loop = True
                        break
                    attempt = task.attempts + 1
                    run = TaskRun(
                        task_id=task.id, goal_id=goal.id, attempt_no=attempt, route=route.tier,
                        provider=route.provider, model=route.model, status=RunStatus.RUNNING,
                        started_at=now, heartbeat_at=now,
                    )
                    running = task.model_copy(update={
                        "status": TaskStatus.RUNNING, "attempts": attempt, "next_run_at": None,
                        "updated_at": now, "error_code": None, "error_message": None,
                    })
                    async with self._db.transaction():
                        await self._tasks.save(running)
                        await self._runs.create(run)
                    active[task.id] = asyncio.create_task(
                        self._execute_task(
                            goal=goal, task=running, run=run, route=route,
                            release_worker_slot=lambda task_id=task.id: release_worker(task_id),
                            validation_slots=validation_slots,
                        ),
                        name=f"worker-{task.id}",
                    )
                    routes[task.id] = route
                    worker_busy[task.id] = route
                    local_busy += int(route.is_local)
                    cloud_busy += int(not route.is_local)
                    dispatched = True
                    self._log("task.dispatched", goal=goal, task=running, run=run,
                              extra={"tier": route.tier.value, "model": route.model, "attempt": attempt})
                if retry_loop:
                    continue
                if not active:
                    if dispatched:
                        continue
                    if resource_blocked:
                        await asyncio.sleep(settings.scheduler_tick_seconds)
                        continue
                    await self._cancel_unfinished(goal.id, exclude=None)
                    return await self._mark_failed(
                        goal, "scheduler_stalled", "调度器无法继续派发任务（没有可用路线或依赖无法满足）。"
                    )

                wake = asyncio.create_task(slot_released.wait())
                try:
                    await asyncio.wait(
                        {*active.values(), wake},
                        timeout=settings.scheduler_tick_seconds,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    slot_released.clear()
                    wake.cancel()
                    await asyncio.gather(wake, return_exceptions=True)
                for task_id in [tid for tid, worker in active.items() if worker.done()]:
                    worker = active.pop(task_id)
                    routes.pop(task_id, None)
                    worker_busy.pop(task_id, None)
                    if not worker.cancelled() and worker.exception() is not None:
                        self._log("task.unexpected_error", goal=goal,
                                  extra={"task_id": task_id, "error": repr(worker.exception())})
        finally:
            await self._cancel_active(active, routes)

    def _effective_priority(self, task: Task, now: datetime) -> int:
        s = self._settings
        waited = max(0.0, (now - task.updated_at).total_seconds())
        bonus = int(waited // s.priority_aging_interval_seconds) * s.priority_aging_step if s.priority_aging_step > 0 else 0
        return min(100 + s.priority_aging_cap, task.priority + min(bonus, s.priority_aging_cap))

    async def _cancel_active(self, active: dict[str, asyncio.Task[None]], routes: dict[str, ModelRoute]) -> None:
        workers = list(active.values())
        for worker in workers:
            if not worker.done():
                worker.cancel()
        if workers:
            await asyncio.gather(*workers, return_exceptions=True)
        active.clear()
        routes.clear()

    async def _cancel_unfinished(self, goal_id: str, *, exclude: str | None) -> None:
        now = utc_now()
        for task in await self._tasks.list_by_goal(goal_id):
            if task.id == exclude or task.is_terminal:
                continue
            await self._tasks.save(task.model_copy(update={
                "status": TaskStatus.CANCELLED, "updated_at": now, "completed_at": now, "next_run_at": None,
            }))
        for run in await self._runs.list_running(goal_id):
            await self._runs.save(run.model_copy(update={
                "status": RunStatus.CANCELLED, "heartbeat_at": now, "finished_at": now,
                "error_code": "goal_aborted", "error_message": "目标已中止，运行被取消。",
            }))

    async def _cancel_blocked_descendants(
        self, goal: Goal, tasks: Sequence[Task]
    ) -> bool:
        """Cancel unstarted descendants of failed/cancelled tasks (partial mode)."""
        blocked = {
            task.id for task in tasks
            if task.status in {TaskStatus.FAILED, TaskStatus.CANCELLED}
        }
        if not blocked:
            return False
        now = utc_now()
        changed = False
        while True:
            grew = False
            for task in tasks:
                if task.id in blocked:
                    continue
                if task.status in {
                    TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED,
                }:
                    continue
                if not any(dep in blocked for dep in task.depends_on):
                    continue
                if task.status in {
                    TaskStatus.PENDING, TaskStatus.READY, TaskStatus.RETRY_WAIT,
                }:
                    await self._tasks.save(task.model_copy(update={
                        "status": TaskStatus.CANCELLED,
                        "updated_at": now,
                        "completed_at": now,
                        "next_run_at": None,
                        "error_code": "dependency_failed",
                        "error_message": "上游任务未完成，任务已取消。",
                    }))
                    changed = True
                    grew = True
                blocked.add(task.id)
            if not grew:
                return changed

    # ------------------------------------------------------------------ recovery
    async def _recover_running_tasks(self, goal_id: str) -> None:
        """Make interrupted RUNNING tasks resumable and remove their stale runs."""
        now = utc_now()
        for task in await self._tasks.list_by_goal(goal_id):
            if task.status is not TaskStatus.RUNNING:
                continue
            runs = await self._runs.list_by_task(task.id)
            latest = runs[-1] if runs else None
            draft = await self._artifacts.latest_for_task(
                task.id, status=ArtifactStatus.DRAFT, kind=ArtifactKind.TASK_OUTPUT
            )
            if latest is not None and latest.status is RunStatus.SUCCEEDED and draft is not None and draft.run_id == latest.id:
                await self._tasks.save(task.model_copy(update={
                    "status": TaskStatus.VALIDATING, "updated_at": now,
                    "error_code": None, "error_message": None,
                }))
                continue
            attempts = task.attempts
            if latest is not None:
                await self._delete_run(latest.id)
                attempts = max(0, task.attempts - 1)
            await self._tasks.save(task.model_copy(update={
                "status": TaskStatus.READY, "attempts": attempts, "updated_at": now,
                "next_run_at": None, "error_code": None, "error_message": None,
            }))
        for run in await self._runs.list_running(goal_id):
            await self._delete_run(run.id)

    async def _delete_run(self, run_id: str) -> None:
        await self._db.execute("DELETE FROM task_runs WHERE id = ?", (run_id,))

    async def _finalize_cancel(self, goal: Goal) -> Goal:
        return await cancel_goal(self._db, goal.id)

    # ------------------------------------------------------------------ task execution
    async def _execute_task(
        self, *, goal: Goal, task: Task, run: TaskRun, route: ModelRoute,
        release_worker_slot: Callable[[], None] | None = None,
        validation_slots: asyncio.Semaphore | None = None,
    ) -> None:
        worker_started = time.perf_counter()
        cache_descriptor: CacheDescriptor | None = None
        cache_hit = False
        worker_called = False
        try:
            accepted = await self._artifacts.list_by_goal(
                goal.id, kind=ArtifactKind.TASK_OUTPUT, statuses=[ArtifactStatus.ACCEPTED]
            )
            by_task = {a.task_id: a for a in accepted if a.task_id}
            upstream = [by_task[d] for d in task.depends_on if d in by_task]
            memories = await self._memory.list_by_goal(goal.id, statuses=[MemoryStatus.VERIFIED])
            memory_notes = [m.content for m in memories]
            descriptor_builder = getattr(self._worker_executor, "cache_descriptor", None)
            if self._task_cache is not None and callable(descriptor_builder):
                try:
                    cache_descriptor = descriptor_builder(
                        goal=goal, task=task, route=route,
                        upstream_artifacts=upstream, memory_notes=memory_notes,
                    )
                except Exception as exc:  # noqa: BLE001 - cache must never block dispatch
                    cache_descriptor = None
                    self._log("task.cache_descriptor_failed", goal=goal, task=task, run=run,
                              extra={"error": f"{type(exc).__name__}: {exc}"[:300]})
                if cache_descriptor is not None:
                    try:
                        cached = await self._task_cache.get(cache_descriptor)
                    except Exception as exc:  # noqa: BLE001 - a cache fault is a miss
                        cached = None
                        self._log("task.cache_lookup_failed", goal=goal, task=task, run=run,
                                  extra={"error": f"{type(exc).__name__}: {exc}"[:300]})
                    if cached is not None:
                        output = cached
                        cache_hit = True
                        self._cache_hits += 1
                        self._log("task.cache_hit", goal=goal, task=task, run=run)
                    else:
                        self._cache_misses += 1
            if not cache_hit:
                worker_called = True
                worker_call = self._worker_executor.execute(
                    goal=goal, task=task, run=run, route=route,
                    upstream_artifacts=upstream, memory_notes=memory_notes,
                )
                task_timeout = self._settings.task_timeout_seconds
                if task_timeout > 0:
                    try:
                        output = await asyncio.wait_for(worker_call, timeout=task_timeout)
                    except TimeoutError as exc:
                        raise TaskTimeoutError(
                            f"工蚁任务在 {task_timeout:g} 秒内未完成",
                            details={
                                "task_id": task.id,
                                "run_id": run.id,
                                "timeout_seconds": task_timeout,
                            },
                        ) from exc
                else:
                    output = await worker_call
        except BudgetExceededError as exc:
            self._pause_requests[goal.id] = self._message(exc)
            await self._rollback_worker_attempt(task=task, run=run)
            return
        except Exception as exc:  # noqa: BLE001
            await self._handle_task_exception(goal=goal, task=task, run=run, exc=exc)
            return
        finally:
            # The model slot and routing budget are free as soon as the worker
            # response is back. Validation below must not idle the next worker.
            if release_worker_slot is not None:
                release_worker_slot()

        if worker_called and route.is_local and self._adaptive is not None:
            self._adaptive.record_local_completion(
                route.model, (time.perf_counter() - worker_started) * 1000
            )

        if validation_slots is not None:
            await validation_slots.acquire()
        try:
            now = utc_now()
            run = run.model_copy(update={"status": RunStatus.SUCCEEDED, "heartbeat_at": now, "finished_at": now})
            try:
                await self._runs.save(run)
                draft = Artifact(
                    goal_id=goal.id, task_id=task.id, run_id=run.id, kind=ArtifactKind.TASK_OUTPUT,
                    title=task.title, summary=output.summary, status=ArtifactStatus.DRAFT,
                    content=output.content, created_at=now,
                    media_type="application/json" if task.output_format is OutputFormat.JSON else "text/markdown",
                )
                await self._artifacts.create(draft)
                await self._replace_proposed_memories(goal.id, task.id, output.memory_notes, now)
                if cache_hit:
                    result = ValidationResult(
                        approved=True, score=100,
                        feedback="缓存命中：沿用在相同上下文、模型与提示词版本下已验证的成果。",
                    )
                    validator, validator_name = ValidatorKind.QUEEN_REVIEW, "cache"
                else:
                    contract_failure = self._contract_validation(task, output)
                    if contract_failure is not None:
                        result, validator, validator_name = contract_failure, ValidatorKind.CONTRACT, "contract"
                    else:
                        plugin_rejection = await self._run_plugin_validators(
                            goal=goal, task=task, run=run, draft=draft
                        )
                        if plugin_rejection is not None:
                            await self._apply_validation(
                                goal=goal, task=task, run=run, draft=draft, result=plugin_rejection
                            )
                            return
                        try:
                            result, validator, validator_name = await self._review_draft(
                                goal=goal, task=task, draft=draft
                            )
                        except BudgetExceededError as exc:
                            self._pause_requests[goal.id] = self._message(exc)
                            await self._tasks.save(task.model_copy(update={
                                "status": TaskStatus.VALIDATING, "updated_at": utc_now(),
                                "error_code": None, "error_message": None,
                            }))
                            return
                record = ValidationRecord.from_result(
                    result, goal_id=goal.id, task_id=task.id, run_id=run.id, artifact_id=draft.id,
                    attempt_no=run.attempt_no, validator=validator, validator_name=validator_name,
                )
                await self._validations.create(record)
                await self._apply_validation(goal=goal, task=task, run=run, draft=draft, result=result)
                if (
                    result.approved
                    and not cache_hit
                    and cache_descriptor is not None
                    and self._task_cache is not None
                ):
                    try:
                        stored = await self._task_cache.put(
                            cache_descriptor, output, task_id=task.id
                        )
                    except Exception as exc:  # noqa: BLE001 - cache must not break delivery
                        stored = False
                        self._log("task.cache_store_failed", goal=goal, task=task, run=run,
                                  extra={"error": f"{type(exc).__name__}: {exc}"[:300]})
                    if stored:
                        self._cache_stores += 1
                        self._log("task.cache_stored", goal=goal, task=task, run=run)
            except Exception as exc:  # noqa: BLE001
                await self._handle_task_exception(goal=goal, task=task, run=run, exc=exc)
        finally:
            if validation_slots is not None:
                validation_slots.release()

    async def _rollback_worker_attempt(self, *, task: Task, run: TaskRun) -> None:
        await self._delete_run(run.id)
        updated = task.model_copy(update={
            "status": TaskStatus.READY, "attempts": max(0, task.attempts - 1),
            "updated_at": utc_now(), "next_run_at": None,
            "error_code": None, "error_message": None,
        })
        await self._tasks.save(updated)
        self._log("task.budget_paused", task=updated, run=run)

    async def _replace_proposed_memories(
        self, goal_id: str, task_id: str, notes: Sequence[str], now: datetime
    ) -> None:
        candidates = await self._memory.list_by_goal(
            goal_id, statuses=[MemoryStatus.PROPOSED, MemoryStatus.VERIFIED]
        )
        existing = [entry for entry in candidates if entry.status is MemoryStatus.PROPOSED]
        seen = {
            _memory_key(entry.content)
            for entry in candidates
            if not (entry.status is MemoryStatus.PROPOSED and entry.task_id == task_id)
        }
        new_entries: list[MemoryEntry] = []
        for note in notes:
            content = note.strip()
            key = _memory_key(content)
            if not key or key in seen:
                continue
            seen.add(key)
            new_entries.append(
                MemoryEntry(
                    goal_id=goal_id, task_id=task_id, kind=MemoryKind.NOTE, content=content,
                    status=MemoryStatus.PROPOSED, created_at=now,
                )
            )
        async with self._db.transaction():
            for entry in existing:
                if entry.task_id == task_id:
                    await self._memory.save(entry.model_copy(update={"status": MemoryStatus.SUPERSEDED}))
            if new_entries:
                await self._memory.create_many(new_entries)

    async def _run_plugin_validators(
        self, *, goal: Goal, task: Task, run: TaskRun | None, draft: Artifact
    ) -> ValidationResult | None:
        """Run plugin validators, persist per-validator records, return first rejection."""
        if self._plugin_manager is None or draft.run_id is None:
            return None
        results = await self._plugin_manager.run_validators(
            goal=goal, task=task, artifact=draft
        )
        rejection: ValidationResult | None = None
        for name, result in results:
            record = ValidationRecord.from_result(
                result,
                goal_id=goal.id,
                task_id=task.id,
                run_id=draft.run_id,
                artifact_id=draft.id,
                attempt_no=run.attempt_no if run is not None else max(1, task.attempts),
                validator=ValidatorKind.PLUGIN,
                validator_name=name,
            )
            await self._validations.create(record)
            if not result.approved:
                rejection = result
                break
        return rejection

    def _contract_validation(self, task: Task, output: Any) -> ValidationResult | None:
        if task.output_format is not OutputFormat.JSON:
            return None
        try:
            json.loads(output.content)
        except json.JSONDecodeError as exc:
            return ValidationResult(
                approved=False, score=0,
                issues=[ValidationIssue(code="invalid_json_output", message=f"任务要求 content 为合法 JSON，但解析失败：{exc.msg}")],
                feedback="请只把合法的 JSON 文本放在 content 字段中（不要用 markdown 代码块包裹），并保持外层 summary/content/memory_notes 结构不变。",
            )
        return None

    async def _review_draft(
        self, *, goal: Goal, task: Task, draft: Artifact
    ) -> tuple[ValidationResult, ValidatorKind, str]:
        """Run the deterministic gate for BALANCED/DEEP, or a legacy Queen review."""
        settings = self._settings
        mode = goal.execution_mode
        use_python_gate = mode in {
            ExecutionMode.BALANCED, ExecutionMode.DEEP
        } or not settings.require_llm_review
        if use_python_gate:
            assessment = assess_worker_output(goal, task, draft.content, settings)
            if not assessment.approved:
                return (
                    ValidationResult(
                        approved=False,
                        score=assessment.score,
                        issues=assessment.issues,
                        feedback=assessment.feedback,
                    ),
                    ValidatorKind.CONTRACT,
                    "python_gate",
                )
            if not (assessment.needs_cloud_review and settings.require_llm_review):
                self._log(
                    "review.python_gate", goal=goal, task=task,
                    run=None, extra={"score": assessment.score},
                )
                return (
                    ValidationResult(
                        approved=True,
                        score=assessment.score,
                        feedback=assessment.feedback,
                    ),
                    ValidatorKind.CONTRACT,
                    "python_gate",
                )
        await self._emit_status(
            goal, LiveStatus.REVIEWING, f"蚁后正在审核：{task.title}", task=task
        )
        result = await self._queen.review(goal, task, draft)
        return result, ValidatorKind.QUEEN_REVIEW, settings.verifier_model

    async def _apply_validation(
        self, *, goal: Goal, task: Task, run: TaskRun | None, draft: Artifact,
        result: ValidationResult,
    ) -> None:
        now = utc_now()
        proposed = [
            entry for entry in await self._memory.list_by_goal(goal.id, statuses=[MemoryStatus.PROPOSED])
            if entry.task_id == task.id
        ]
        if result.approved:
            accepted = draft.model_copy(update={"status": ArtifactStatus.ACCEPTED})
            completed = task.model_copy(update={
                "status": TaskStatus.COMPLETED, "updated_at": now, "completed_at": now,
                "next_run_at": None, "validation_feedback": None, "error_code": None, "error_message": None,
            })
            verified = [
                entry.model_copy(update={"status": MemoryStatus.VERIFIED, "verified_at": max(now, entry.created_at)})
                for entry in proposed
            ]
            async with self._db.transaction():
                await self._artifacts.save(accepted)
                await self._tasks.save(completed)
                for entry in verified:
                    await self._memory.save(entry)
            if self._settings.shared_artifact_files_enabled:
                try:
                    await materialize_shared_artifact(self._settings, accepted)
                except Exception as exc:  # noqa: BLE001 - shared file is an optimization
                    self._log(
                        "shared_artifact.write_failed", goal=goal, task=completed, run=run,
                        extra={"error": f"{type(exc).__name__}: {exc}"[:300]},
                    )
            self._log("task.completed", goal=goal, task=completed, run=run, extra={"validation_score": result.score})
            await self._emit_progress(ProgressEvent(
                kind="partial",
                status=LiveStatus.PARTIAL,
                goal_id=goal.id,
                task_id=task.id,
                title=task.title,
                text=accepted.content,
                is_final=False,
            ))
            return

        feedback = result.feedback.strip() or "; ".join(f"{i.code}: {i.message}" for i in result.issues)
        feedback = (feedback or "验证未通过，请根据验收标准修订。")[:4000]
        exhausted = task.attempts >= task.max_attempts
        updates = {
            "updated_at": now, "validation_feedback": feedback,
            "error_code": "validation_failed" if exhausted else "validation_revise",
            "error_message": feedback[:2000],
        }
        if exhausted:
            updates.update({"status": TaskStatus.FAILED, "completed_at": now, "next_run_at": None})
        else:
            updates.update({"status": TaskStatus.RETRY_WAIT, "next_run_at": now})
        updated = task.model_copy(update=updates)
        superseded = [entry.model_copy(update={"status": MemoryStatus.SUPERSEDED}) for entry in proposed]
        async with self._db.transaction():
            await self._artifacts.save(draft.model_copy(update={"status": ArtifactStatus.REJECTED}))
            await self._tasks.save(updated)
            for entry in superseded:
                await self._memory.save(entry)
        self._log("validation.rejected", goal=goal, task=updated, run=run,
                  extra={"next_status": updated.status.value, "attempts": task.attempts, "max_attempts": task.max_attempts})
        await self._emit_status(goal, LiveStatus.RUNNING, "验收未通过，继续修订或重试")

    async def _handle_task_exception(self, *, goal: Goal, task: Task, run: TaskRun, exc: Exception) -> None:
        now = utc_now()
        code, message = self._code(exc), self._message(exc)
        feedback = task.validation_feedback
        if isinstance(exc, OutputParseError):
            feedback = f"上一次输出不符合要求：{message} 请只输出合法的 WorkerOutput JSON，不要 markdown 代码块。"[:4000]
        force_fail = isinstance(exc, _PERMANENT_TYPES) or code in _PERMANENT_CODES
        if not run.is_terminal:
            await self._runs.save(run.model_copy(update={
                "status": RunStatus.FAILED, "heartbeat_at": now, "finished_at": now,
                "error_code": code, "error_message": message,
            }))
        if not force_fail and task.attempts < task.max_attempts:
            updated = task.model_copy(update={
                "status": TaskStatus.RETRY_WAIT, "updated_at": now, "next_run_at": now,
                "error_code": code, "error_message": message, "validation_feedback": feedback,
            })
            event = "task.retry_scheduled"
        else:
            updated = task.model_copy(update={
                "status": TaskStatus.FAILED, "updated_at": now, "completed_at": now, "next_run_at": None,
                "error_code": code, "error_message": message, "validation_feedback": feedback,
            })
            event = "task.failed"
        await self._tasks.save(updated)
        self._log(event, goal=goal, task=updated, run=run, extra={"error_code": code, "error": message[:300]})

    # ------------------------------------------------------------------ helpers
    async def _emit_progress(self, event: ProgressEvent) -> None:
        callback = self._progress
        if callback is None:
            return
        try:
            result = callback(event)
            if inspect.isawaitable(result):
                await result
        except Exception as exc:  # noqa: BLE001 - presentation must not break a goal
            self._logger.warning(
                "progress.emit_failed",
                extra={"event": "progress.emit_failed", "error": f"{type(exc).__name__}: {exc}"[:300]},
            )

    async def _emit_status(
        self, goal: Goal, status: LiveStatus, message: str, *, task: Task | None = None
    ) -> None:
        await self._emit_progress(ProgressEvent(
            kind="status",
            status=status,
            goal_id=goal.id,
            task_id=task.id if task is not None else None,
            title=task.title if task is not None else None,
            text=message,
        ))

    def _delta_callback(self, goal: Goal):
        if self._progress is None:
            return None

        async def _on_delta(text: str) -> None:
            if text:
                await self._emit_progress(ProgressEvent(
                    kind="delta", status=LiveStatus.RUNNING, goal_id=goal.id, text=text,
                ))

        return _on_delta

    def _available_tool_names(self) -> tuple[str, ...]:
        if self._plugin_manager is None:
            return ()
        return tuple(self._plugin_manager.available_tool_names())

    def _final_path(self, goal: Goal) -> Path | None:
        if goal.status is not GoalStatus.COMPLETED:
            return None
        path = self._settings.outputs_dir / goal.id / "final.md"
        return path if path.is_file() else None

    async def _pause_goal(self, goal: Goal, message: str, *, stage: str = "") -> Goal:
        now = utc_now()
        reason = f"{stage}预算不足：{message}" if stage else f"预算不足：{message}"
        paused = goal.model_copy(update={
            "status": GoalStatus.PAUSED, "pause_reason": reason[:300], "error_code": "budget_exceeded",
            "error_message": message[:4000], "updated_at": now, "finished_at": None,
        })
        await self._goals.save(paused)
        self._log("goal.paused", goal=paused, extra={"pause_reason": paused.pause_reason})
        return paused

    def _label(self, task: Task) -> str:
        return f"{task.plan_key} / {task.title}" if task.plan_key else task.title

    def _code(self, exc: Exception) -> str:
        code = getattr(exc, "code", None)
        return code[:100] if isinstance(code, str) and code else f"unexpected_{type(exc).__name__.lower()}"[:100]

    def _message(self, exc: Exception) -> str:
        return (str(exc).strip() or type(exc).__name__)[:4000]

    async def _mark_failed(self, goal: Goal, error_code: str, error_message: str) -> Goal:
        now = utc_now()
        failed = goal.model_copy(update={
            "status": GoalStatus.FAILED, "error_code": (error_code or "engine_error")[:100],
            "error_message": (error_message.strip() or "未知错误")[:4000],
            "pause_reason": None, "updated_at": now, "finished_at": now,
        })
        await self._goals.save(failed)
        self._log("goal.failed", goal=failed, extra={"error_code": failed.error_code})
        await self._emit_status(failed, LiveStatus.FAILED, failed.error_message or "目标失败")
        return failed

    async def _fail(self, goal: Goal, error_code: str, error_message: str) -> RunResult:
        return await self._result(await self._mark_failed(goal, error_code, error_message))

    async def _result(self, goal: Goal, *, final_path: Path | None = None) -> RunResult:
        tasks = await self._tasks.list_by_goal(goal.id)
        return RunResult(
            goal=goal, final_path=final_path, task_count=len(tasks),
            completed_tasks=sum(1 for t in tasks if t.status is TaskStatus.COMPLETED),
            failed_tasks=sum(1 for t in tasks if t.status is TaskStatus.FAILED),
        )

    def _log(self, event: str, *, goal: Goal | None = None, task: Task | None = None,
             run: TaskRun | None = None, extra: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"event": event}
        if goal is not None:
            payload["goal_id"] = goal.id
        if task is not None:
            payload["task_id"] = task.id
        if run is not None:
            payload["run_id"] = run.id
            payload["worker_id"] = run.worker_id
        for key, value in (extra or {}).items():
            if key not in {"event", "goal_id", "task_id", "run_id", "worker_id"}:
                payload[key] = value
        self._logger.info(event, extra=payload)


__all__ = ["NestEngine", "RunResult"]
