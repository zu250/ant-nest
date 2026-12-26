"""Tests for typed SQLite repositories, reservations and the engine lease."""

from __future__ import annotations

import hashlib
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from ant_nest.errors import ConflictError, NotFoundError
from ant_nest.schemas import (
    Artifact,
    ArtifactKind,
    ArtifactStatus,
    CostBreakdown,
    Goal,
    GoalStatus,
    LLMCallRecord,
    LLMPurpose,
    MemoryEntry,
    MemoryKind,
    MemoryStatus,
    OutputFormat,
    RouteTier,
    RunStatus,
    Task,
    TaskRun,
    TaskSpec,
    TaskStatus,
    TokenUsage,
    ValidationIssue,
    ValidationRecord,
    ValidationResult,
    ValidatorKind,
    utc_now,
)
from ant_nest.storage.database import Database
from ant_nest.storage.repositories import (
    ArtifactRepository,
    BudgetReservation,
    EngineLeaseRepository,
    GoalRepository,
    LLMCallRepository,
    MemoryRepository,
    PlanRecord,
    PlanRepository,
    ReservationRepository,
    ReservationStatus,
    RunRepository,
    TaskRepository,
    ValidationRepository,
)


@pytest.fixture
async def db(tmp_path: Path) -> Database:
    database = Database(tmp_path / "repositories.db")
    await database.initialize()
    try:
        yield database
    finally:
        await database.close()


def _make_goal(**overrides: object) -> Goal:
    data: dict[str, object] = {"prompt": "请完成测试目标", "title": "测试目标"}
    data.update(overrides)
    return Goal(**data)  # type: ignore[arg-type]


async def _seed_execution(
    db: Database, *, run_status: RunStatus = RunStatus.RUNNING
) -> tuple[Goal, Task, TaskRun]:
    goal = _make_goal()
    await GoalRepository(db).create(goal)
    task = Task(
        goal_id=goal.id,
        title="测试任务",
        description="完成任务说明",
        acceptance_criteria=["满足验收标准"],
    )
    await TaskRepository(db).create(task)
    now = utc_now()
    finished_at = None if run_status is RunStatus.RUNNING else now
    run = TaskRun(
        task_id=task.id,
        goal_id=goal.id,
        attempt_no=1,
        status=run_status,
        started_at=now,
        heartbeat_at=now,
        finished_at=finished_at,
    )
    await RunRepository(db).create(run)
    return goal, task, run


async def test_goal_repository_crud_budget_cancel_and_list(db: Database) -> None:
    repo = GoalRepository(db)
    t0 = utc_now()
    goal = _make_goal(
        constraints=["约束一"],
        acceptance_criteria=["验收一"],
        priority=70,
        budget_usd=Decimal("2.00"),
        token_budget=1000,
        allow_cloud_workers=False,
        created_at=t0,
        updated_at=t0,
    )
    assert await repo.create(goal) == goal
    assert await repo.get(goal.id) == goal
    assert await repo.get("g_missing") is None

    with pytest.raises(ConflictError):
        await repo.create(goal)

    running = goal.model_copy(
        update={"status": GoalStatus.RUNNING, "updated_at": t0 + timedelta(seconds=5)}
    )
    await repo.save(running)
    assert await repo.get(goal.id) == running

    with pytest.raises(NotFoundError):
        await repo.save(_make_goal(id="g_missing"))

    updated = await repo.add_budget(
        goal.id,
        add_usd=Decimal("1.50"),
        add_tokens=500,
        now=t0 + timedelta(seconds=10),
    )
    assert updated.budget_usd == Decimal("3.50")
    assert updated.token_budget == 1500
    assert (await repo.get(goal.id)) == updated

    with pytest.raises(ValueError):
        await repo.add_budget(goal.id, add_usd=Decimal("-1"))
    with pytest.raises(NotFoundError):
        await repo.add_budget("g_missing", add_usd=Decimal("1"))

    cancelled = await repo.request_cancel(goal.id, now=t0 + timedelta(seconds=20))
    assert cancelled.cancel_requested is True
    same = await repo.request_cancel(goal.id, now=t0 + timedelta(seconds=30))
    assert same.updated_at == cancelled.updated_at

    second = _make_goal(
        title="第二个目标",
        created_at=t0 + timedelta(seconds=1),
        updated_at=t0 + timedelta(seconds=1),
    )
    await repo.create(second)

    assert [g.id for g in await repo.list()] == [second.id, goal.id]
    assert [g.id for g in await repo.list([GoalStatus.PLANNING])] == [second.id]
    assert await repo.list([]) == []
    assert [g.id for g in await repo.list(newest_first=False)] == [goal.id, second.id]
    with pytest.raises(ValueError):
        await repo.list(limit=-1)

    failed = cancelled.model_copy(
        update={"status": GoalStatus.FAILED, "updated_at": t0 + timedelta(seconds=40)}
    )
    await repo.save(failed)
    with pytest.raises(ConflictError):
        await repo.add_budget(goal.id, add_usd=Decimal("1"))
    terminal_cancel = await repo.request_cancel(goal.id, now=t0 + timedelta(seconds=50))
    assert terminal_cancel.cancel_requested is True
    assert terminal_cancel.status is GoalStatus.FAILED


async def test_plan_repository_crud_and_conflicts(db: Database) -> None:
    goal = _make_goal()
    await GoalRepository(db).create(goal)
    repo = PlanRepository(db)
    raw_one = {"summary": "计划一", "tasks": [{"key": "T1"}]}
    plan_one = PlanRecord(
        goal_id=goal.id,
        version=1,
        summary="计划一",
        model="deepseek-v4-pro",
        raw_plan=raw_one,
    )
    plan_two = PlanRecord(goal_id=goal.id, version=2, summary="计划二")

    await repo.create(plan_one)
    await repo.create(plan_two)

    assert await repo.get(plan_one.id) == plan_one
    assert await repo.get("plan_missing") is None
    assert await repo.latest_for_goal(goal.id) == plan_two
    assert await repo.list_for_goal(goal.id) == [plan_one, plan_two]
    assert await repo.latest_for_goal("g_missing") is None

    with pytest.raises(ConflictError):
        await repo.create(PlanRecord(goal_id=goal.id, version=2, summary="版本冲突"))
    with pytest.raises(ConflictError):
        await repo.create(PlanRecord(goal_id="g_missing", version=1, summary="外键失败"))


async def test_task_repository_roundtrip_save_and_errors(db: Database) -> None:
    goal = _make_goal()
    await GoalRepository(db).create(goal)
    plan = await PlanRepository(db).create(
        PlanRecord(goal_id=goal.id, version=1, summary="任务计划")
    )
    repo = TaskRepository(db)

    spec_one = TaskSpec(
        key="T1",
        title="任务甲",
        description="完成甲",
        acceptance_criteria=["甲通过"],
        priority=60,
        complexity=2,
    )
    spec_two = TaskSpec(
        key="T2",
        title="任务乙",
        description="完成乙",
        acceptance_criteria=["乙通过"],
        priority=80,
        complexity=4,
        depends_on=["T1"],
        requested_tools=["word_count"],
        output_format="json",
    )
    task_one = Task.from_spec(spec_one, goal_id=goal.id, max_attempts=4)
    task_two = Task.from_spec(spec_two, goal_id=goal.id, depends_on=[task_one.id])

    await repo.create_many([task_two, task_one], plan_id=plan.id)
    listed = await repo.list_by_goal(goal.id)
    assert [task.id for task in listed] == [task_two.id, task_one.id]
    assert await repo.get(task_two.id) == task_two
    assert await repo.get("tsk_missing") is None
    assert [task.id for task in await repo.list_by_goal(goal.id, statuses=[TaskStatus.PENDING])] == [
        task_two.id,
        task_one.id,
    ]
    assert await repo.list_by_goal(goal.id, statuses=[TaskStatus.READY]) == []
    assert await repo.list_by_goal(goal.id, statuses=[]) == []

    t1 = task_two.created_at
    running = task_two.model_copy(
        update={
            "status": TaskStatus.RUNNING,
            "attempts": 1,
            "updated_at": t1 + timedelta(seconds=2),
            "validation_feedback": "上一次缺少示例",
            "error_code": "provider_timeout",
            "error_message": "模拟错误",
        }
    )
    await repo.save(running)
    assert await repo.get(task_two.id) == running

    no_deps = running.model_copy(update={"depends_on": []})
    await repo.save(no_deps)
    assert (await repo.get(task_two.id)).depends_on == []  # type: ignore[union-attr]
    restored = no_deps.model_copy(update={"depends_on": [task_one.id]})
    await repo.save(restored)
    assert (await repo.get(task_two.id)).depends_on == [task_one.id]  # type: ignore[union-attr]

    missing = Task(
        id="tsk_missing",
        goal_id=goal.id,
        title="不存在",
        description="不存在",
        acceptance_criteria=["标准"],
    )
    with pytest.raises(NotFoundError):
        await repo.save(missing)

    bad_dep = Task(
        goal_id=goal.id,
        title="坏依赖",
        description="依赖不存在",
        acceptance_criteria=["标准"],
        depends_on=["tsk_missing"],
    )
    with pytest.raises(ConflictError):
        await repo.create(bad_dep)
    with pytest.raises(ConflictError):
        await repo.create(
            Task(
                goal_id=goal.id,
                title="坏计划",
                description="计划不存在",
                acceptance_criteria=["标准"],
            ),
            plan_id="plan_missing",
        )
    assert len(await repo.list_by_goal(goal.id)) == 2

    single = Task(
        goal_id=goal.id,
        title="单独创建",
        description="测试 create 便捷方法",
        acceptance_criteria=["标准"],
    )
    assert await repo.create(single, plan_id=plan.id) == single
    row = await db.fetchone("SELECT plan_id FROM tasks WHERE id = ?", (single.id,))
    assert row is not None and row["plan_id"] == plan.id

    assert await repo.create_many([]) == []
    with pytest.raises(ValueError):
        await repo.create_many(
            [
                single,
                Task(
                    goal_id="g_other",
                    title="另一目标",
                    description="混合目标",
                    acceptance_criteria=["标准"],
                ),
            ]
        )


async def test_run_repository_constraints(db: Database) -> None:
    goal, task, _ = await _seed_execution(db, run_status=RunStatus.SUCCEEDED)
    runs = RunRepository(db)
    now = utc_now()
    run_one = TaskRun(
        task_id=task.id,
        goal_id=goal.id,
        attempt_no=2,
        route=RouteTier.LOCAL_SMALL,
        provider="ollama",
        model="local-small",
        started_at=now,
        heartbeat_at=now,
    )
    run_two = TaskRun(
        task_id=task.id,
        goal_id=goal.id,
        attempt_no=3,
        started_at=now + timedelta(seconds=1),
        heartbeat_at=now + timedelta(seconds=1),
    )

    # Seed helper's run is SUCCEEDED, so attempt 2 is allowed; attempt 2 twice is not.
    await runs.create(run_one)
    with pytest.raises(ConflictError):
        await runs.create(run_one.model_copy(update={"worker_id": "wrk_duplicate_attempt"}))
    with pytest.raises(ConflictError):
        await runs.create(run_two)  # second RUNNING run for the same task
    with pytest.raises(ConflictError):
        await runs.create(
            TaskRun(
                task_id=task.id,
                goal_id=goal.id,
                attempt_no=4,
                status=RunStatus.CANCELLED,
                worker_id=run_one.worker_id,
            )
        )

    assert await runs.get(run_one.id) == run_one
    done = run_one.model_copy(
        update={
            "status": RunStatus.SUCCEEDED,
            "heartbeat_at": now + timedelta(seconds=2),
            "finished_at": now + timedelta(seconds=2),
        }
    )
    await runs.save(done)
    assert await runs.get(run_one.id) == done
    await runs.create(run_two)

    all_runs = await runs.list_by_task(task.id)
    assert [run.attempt_no for run in all_runs] == [1, 2, 3]
    assert [run.id for run in await runs.list_running()] == [run_two.id]
    assert [run.id for run in await runs.list_running(goal.id)] == [run_two.id]
    assert await runs.list_running("g_other") == []

    with pytest.raises(NotFoundError):
        await runs.save(run_two.model_copy(update={"id": "run_missing"}))


async def test_artifact_repository_versions_and_final(db: Database) -> None:
    goal, task, run = await _seed_execution(db, run_status=RunStatus.SUCCEEDED)
    repo = ArtifactRepository(db)
    first = Artifact(
        goal_id=goal.id,
        task_id=task.id,
        run_id=run.id,
        kind=ArtifactKind.TASK_OUTPUT,
        title="草稿一",
        content="第一版内容",
    )
    await repo.create(first)
    assert await repo.get(first.id) == first
    assert await repo.latest_for_task(task.id) == first
    assert await repo.list_by_goal(goal.id) == [first]

    accepted = first.model_copy(
        update={"status": ArtifactStatus.ACCEPTED, "content": "修订后的内容"}
    )
    await repo.save(accepted)
    loaded = await repo.get(first.id)
    assert loaded == accepted
    assert loaded is not None
    assert loaded.sha256 == hashlib.sha256("修订后的内容".encode("utf-8")).hexdigest()
    assert await repo.latest_for_task(task.id, status=ArtifactStatus.DRAFT) is None

    second = Artifact(
        goal_id=goal.id,
        task_id=task.id,
        run_id=run.id,
        kind=ArtifactKind.TASK_OUTPUT,
        title="草稿二",
        content="第二版内容",
        created_at=utc_now() + timedelta(seconds=5),
    )
    await repo.create(second)
    assert [
        item.id
        for item in await repo.list_by_goal(
            goal.id, kind=ArtifactKind.TASK_OUTPUT, statuses=[ArtifactStatus.ACCEPTED, ArtifactStatus.DRAFT]
        )
    ] == [first.id, second.id]
    assert [item.id for item in await repo.list_by_goal(goal.id, statuses=[ArtifactStatus.DRAFT])] == [second.id]
    assert await repo.list_by_goal(goal.id, statuses=[]) == []
    assert await repo.latest_for_task(task.id) == second

    final = Artifact(
        goal_id=goal.id,
        kind=ArtifactKind.FINAL,
        title="最终交付物",
        status=ArtifactStatus.FINAL,
        content="最终结果",
    )
    await repo.create(final)
    assert await repo.get_final(goal.id) == final
    assert await repo.get_final("g_other") is None

    with pytest.raises(NotFoundError):
        await repo.save(final.model_copy(update={"id": "art_missing"}))
    with pytest.raises(ConflictError):
        await repo.create(
            Artifact(
                goal_id="g_missing",
                kind=ArtifactKind.FINAL,
                title="坏外键",
                status=ArtifactStatus.FINAL,
                content="内容",
            )
        )


async def test_memory_and_validation_repositories(db: Database) -> None:
    goal, task, run = await _seed_execution(db, run_status=RunStatus.SUCCEEDED)
    artifact = await ArtifactRepository(db).create(
        Artifact(
            goal_id=goal.id,
            task_id=task.id,
            run_id=run.id,
            kind=ArtifactKind.TASK_OUTPUT,
            title="任务成果",
            content="成果内容",
        )
    )
    base = utc_now()
    memory = MemoryRepository(db)
    constraint = MemoryEntry(
        goal_id=goal.id,
        kind=MemoryKind.CONSTRAINT,
        content="必须用中文输出",
        status=MemoryStatus.VERIFIED,
        tags=["语言"],
        created_at=base,
        verified_at=base + timedelta(seconds=1),
    )
    note_one = MemoryEntry(
        goal_id=goal.id,
        task_id=task.id,
        kind=MemoryKind.NOTE,
        content="待验收结论一",
        created_at=base + timedelta(seconds=1),
    )
    note_two = MemoryEntry(
        goal_id=goal.id,
        task_id=task.id,
        kind=MemoryKind.NOTE,
        content="待验收结论二",
        created_at=base + timedelta(seconds=2),
    )
    await memory.create(constraint)
    await memory.create_many([note_one, note_two])
    assert await memory.get(constraint.id) == constraint
    assert [entry.id for entry in await memory.list_by_goal(goal.id)] == [
        constraint.id,
        note_one.id,
        note_two.id,
    ]
    assert [entry.id for entry in await memory.list_by_goal(goal.id, statuses=[MemoryStatus.PROPOSED])] == [
        note_one.id,
        note_two.id,
    ]
    assert [entry.id for entry in await memory.list_by_goal(goal.id, kinds=[MemoryKind.NOTE])] == [
        note_one.id,
        note_two.id,
    ]
    assert await memory.list_by_goal(goal.id, statuses=[]) == []

    verified_note = note_one.model_copy(
        update={"status": MemoryStatus.VERIFIED, "verified_at": base + timedelta(seconds=3)}
    )
    await memory.save(verified_note)
    assert await memory.get(note_one.id) == verified_note
    with pytest.raises(NotFoundError):
        await memory.save(note_one.model_copy(update={"id": "mem_missing"}))
    with pytest.raises(ValueError):
        await memory.create_many([note_one, MemoryEntry(goal_id="g_other", content="其他目标")])

    validations = ValidationRepository(db)
    approved_result = ValidationResult(approved=True, score=95)
    rejected_result = ValidationResult(
        approved=False,
        score=30,
        issues=[ValidationIssue(code="missing_summary", message="缺少摘要")],
        feedback="请补充摘要",
    )
    approved = ValidationRecord.from_result(
        approved_result,
        goal_id=goal.id,
        task_id=task.id,
        run_id=run.id,
        artifact_id=artifact.id,
        attempt_no=1,
        validator=ValidatorKind.CONTRACT,
    )
    rejected = ValidationRecord.from_result(
        rejected_result,
        goal_id=goal.id,
        task_id=task.id,
        run_id=run.id,
        artifact_id=artifact.id,
        attempt_no=1,
        validator=ValidatorKind.QUEEN_REVIEW,
        validator_name="deepseek-flash",
    )
    await validations.create(approved)
    await validations.create(rejected)
    assert await validations.get(approved.id) == approved
    assert [record.id for record in await validations.list_by_task(task.id)] == [
        approved.id,
        rejected.id,
    ]
    assert [record.id for record in await validations.list_by_run(run.id)] == [
        approved.id,
        rejected.id,
    ]
    with pytest.raises(ConflictError):
        await validations.create(
            ValidationRecord.from_result(
                approved_result,
                goal_id=goal.id,
                task_id=task.id,
                run_id=run.id,
                artifact_id="art_missing",
                attempt_no=1,
                validator=ValidatorKind.CONTRACT,
            )
        )


async def test_llm_call_repository_roundtrip_and_filters(db: Database) -> None:
    goal, task, run = await _seed_execution(db)
    repo = LLMCallRepository(db)
    now = utc_now()
    planner = LLMCallRecord(
        goal_id=goal.id,
        purpose=LLMPurpose.QUEEN_PLAN,
        provider="deepseek",
        model="deepseek-v4-pro",
        usage=TokenUsage(
            input_tokens=100, cached_input_tokens=20, output_tokens=50, reasoning_tokens=10
        ),
        cost=CostBreakdown(api_cost_usd=Decimal("0.0123")),
        price_snapshot={"effective_date": "2026-12-20"},
        raw_usage={"prompt_tokens": 100, "completion_tokens": 50},
        request_id="req-plan",
        started_at=now,
        finished_at=now + timedelta(milliseconds=500),
        duration_ms=500,
    )
    worker = LLMCallRecord(
        goal_id=goal.id,
        task_id=task.id,
        run_id=run.id,
        purpose=LLMPurpose.WORKER_EXECUTE,
        provider="ollama",
        model="local-small",
        usage=TokenUsage(input_tokens=50, output_tokens=20),
        cost=CostBreakdown(compute_cost_usd=Decimal("0.001")),
        started_at=now + timedelta(seconds=1),
        finished_at=now + timedelta(seconds=2),
        duration_ms=1000,
    )
    await repo.create(planner)
    await repo.create(worker)

    assert await repo.get(planner.id) == planner
    loaded_worker = await repo.get(worker.id)
    assert loaded_worker == worker
    assert loaded_worker is not None
    assert loaded_worker.usage.total_tokens == 70
    assert loaded_worker.cost.total_cost_usd == Decimal("0.001")

    assert [call.id for call in await repo.list_by_goal(goal.id)] == [planner.id, worker.id]
    assert [
        call.id
        for call in await repo.list_by_goal(goal.id, purposes=[LLMPurpose.WORKER_EXECUTE])
    ] == [worker.id]
    assert [call.id for call in await repo.list_by_goal(goal.id, task_id=task.id)] == [worker.id]
    assert [call.id for call in await repo.list_by_goal(goal.id, limit=1)] == [planner.id]
    assert await repo.list_by_goal(goal.id, purposes=[]) == []
    with pytest.raises(ValueError):
        await repo.list_by_goal(goal.id, limit=-1)
    assert await repo.list_by_run(run.id) == [worker]

    missing_ref = LLMCallRecord(
        goal_id=goal.id,
        task_id="tsk_missing",
        purpose=LLMPurpose.WORKER_EXECUTE,
        provider="ollama",
        model="local-small",
    )
    with pytest.raises(ConflictError):
        await repo.create(missing_ref)


async def test_reservation_repository_lifecycle(db: Database) -> None:
    goal, task, run = await _seed_execution(db)
    reservations = ReservationRepository(db)
    calls = LLMCallRepository(db)
    now = utc_now()

    active = BudgetReservation(
        goal_id=goal.id,
        task_id=task.id,
        run_id=run.id,
        purpose=LLMPurpose.WORKER_EXECUTE,
        amount_usd=Decimal("0.05"),
        amount_tokens=1000,
        created_at=now,
        updated_at=now,
        expires_at=now + timedelta(seconds=60),
    )
    short_lived = BudgetReservation(
        goal_id=goal.id,
        purpose=LLMPurpose.QUEEN_REVIEW,
        amount_usd=Decimal("0.01"),
        amount_tokens=200,
        created_at=now,
        updated_at=now,
        expires_at=now + timedelta(seconds=5),
    )
    await reservations.create(active)
    await reservations.create(short_lived)
    assert await reservations.get(active.id) == active
    assert await reservations.get("res_missing") is None
    assert [item.id for item in await reservations.list_active(goal.id)] == [active.id, short_lived.id]
    assert [
        item.id
        for item in await reservations.list_by_goal(goal.id, statuses=[ReservationStatus.ACTIVE])
    ] == [active.id, short_lived.id]
    assert await reservations.list_by_goal(goal.id, statuses=[]) == []

    call = await calls.create(
        LLMCallRecord(
            goal_id=goal.id,
            task_id=task.id,
            run_id=run.id,
            purpose=LLMPurpose.WORKER_EXECUTE,
            provider="ollama",
            model="local-small",
        )
    )
    settled = await reservations.settle(
        active.id, llm_call_id=call.id, now=now + timedelta(seconds=10)
    )
    assert settled.status is ReservationStatus.SETTLED
    assert settled.llm_call_id == call.id
    assert (await reservations.get(active.id)) == settled
    with pytest.raises(ConflictError):
        await reservations.settle(active.id)
    with pytest.raises(ConflictError):
        await reservations.release(active.id)

    released = await reservations.release(short_lived.id, now=now + timedelta(seconds=6))
    assert released.status is ReservationStatus.RELEASED
    with pytest.raises(ConflictError):
        await reservations.release(short_lived.id)
    with pytest.raises(NotFoundError):
        await reservations.settle("res_missing")
    with pytest.raises(NotFoundError):
        await reservations.release("res_missing")

    expired = BudgetReservation(
        goal_id=goal.id,
        purpose=LLMPurpose.QUEEN_PLAN,
        amount_usd=Decimal("0.02"),
        amount_tokens=100,
        created_at=now,
        updated_at=now,
        expires_at=now + timedelta(seconds=5),
    )
    future = BudgetReservation(
        goal_id=goal.id,
        purpose=LLMPurpose.QUEEN_PLAN,
        amount_usd=Decimal("0.02"),
        amount_tokens=100,
        created_at=now,
        updated_at=now,
        expires_at=now + timedelta(seconds=100),
    )
    await reservations.create(expired)
    await reservations.create(future)
    cleaned = await reservations.release_expired(now=now + timedelta(seconds=5))
    assert [item.id for item in cleaned] == [expired.id]
    assert (await reservations.get(expired.id)).status is ReservationStatus.RELEASED  # type: ignore[union-attr]
    assert (await reservations.get(future.id)).status is ReservationStatus.ACTIVE  # type: ignore[union-attr]
    assert await reservations.release_expired(now=now + timedelta(seconds=5)) == []

    bad_settle = BudgetReservation(
        goal_id=goal.id,
        purpose=LLMPurpose.QUEEN_REVIEW,
        amount_usd=Decimal("0.01"),
        amount_tokens=10,
    )
    await reservations.create(bad_settle)
    with pytest.raises(ConflictError):
        await reservations.settle(bad_settle.id, llm_call_id="call_missing")
    assert (await reservations.get(bad_settle.id)).status is ReservationStatus.ACTIVE  # type: ignore[union-attr]


async def test_engine_lease_lifecycle(db: Database) -> None:
    leases = EngineLeaseRepository(db)
    t0 = utc_now()
    assert await leases.get() is None

    assert await leases.acquire("engine_a", ttl_seconds=60, now=t0) is True
    lease = await leases.get()
    assert lease is not None
    assert lease.owner_id == "engine_a"
    assert lease.acquired_at == t0
    assert lease.heartbeat_at == t0
    assert lease.expires_at == t0 + timedelta(seconds=60)

    assert await leases.acquire("engine_b", ttl_seconds=60, now=t0 + timedelta(seconds=10)) is False
    assert await leases.renew("engine_b", ttl_seconds=60, now=t0 + timedelta(seconds=10)) is False
    assert await leases.renew("engine_a", ttl_seconds=60, now=t0 + timedelta(seconds=10)) is True
    lease = await leases.get()
    assert lease is not None
    assert lease.acquired_at == t0
    assert lease.heartbeat_at == t0 + timedelta(seconds=10)
    assert lease.expires_at == t0 + timedelta(seconds=70)

    assert await leases.acquire("engine_a", ttl_seconds=30, now=t0 + timedelta(seconds=20)) is True
    lease = await leases.get()
    assert lease is not None
    assert lease.acquired_at == t0
    assert lease.expires_at == t0 + timedelta(seconds=50)

    assert await leases.renew("engine_a", ttl_seconds=60, now=t0 + timedelta(seconds=50)) is False
    assert await leases.acquire("engine_b", ttl_seconds=30, now=t0 + timedelta(seconds=50)) is True
    lease = await leases.get()
    assert lease is not None
    assert lease.owner_id == "engine_b"
    assert lease.acquired_at == t0 + timedelta(seconds=50)
    assert lease.expires_at == t0 + timedelta(seconds=80)

    assert await leases.release("engine_a") is False
    assert await leases.release("engine_b") is True
    assert await leases.get() is None
    assert await leases.acquire("engine_c", ttl_seconds=60) is True
    with pytest.raises(ValueError):
        await leases.acquire("engine_c", ttl_seconds=0)


async def test_repository_composition_and_rollback(db: Database) -> None:
    goal = _make_goal()
    await GoalRepository(db).create(goal)
    plans = PlanRepository(db)
    tasks = TaskRepository(db)

    plan = PlanRecord(goal_id=goal.id, version=1, summary="将被回滚的计划")
    task = Task(
        goal_id=goal.id,
        title="将被回滚的任务",
        description="测试跨仓储事务",
        acceptance_criteria=["标准"],
    )
    with pytest.raises(ConflictError):
        async with db.transaction():
            await plans.create(plan)
            await tasks.create_many([task, task])  # second insert duplicates the primary key
    assert await plans.get(plan.id) is None
    assert await tasks.list_by_goal(goal.id) == []

    plan_two = PlanRecord(goal_id=goal.id, version=1, summary="提交的计划")
    task_two = Task(
        goal_id=goal.id,
        title="任务",
        description="测试计划关联",
        acceptance_criteria=["标准"],
    )
    async with db.transaction():
        await plans.create(plan_two)
        await tasks.create(task_two, plan_id=plan_two.id)
    row = await db.fetchone("SELECT plan_id FROM tasks WHERE id = ?", (task_two.id,))
    assert row is not None and row["plan_id"] == plan_two.id
