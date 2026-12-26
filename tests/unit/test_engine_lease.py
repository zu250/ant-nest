"""Tests for the single-engine lease, heartbeat renewal and lease-loss stop."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from ant_nest.config import Settings
from ant_nest.core import NestEngine
from ant_nest.errors import LeaseError
from ant_nest.providers.router import ModelRouter
from ant_nest.schemas import (
    Artifact,
    Goal,
    GoalCreate,
    GoalStatus,
    PlanDraft,
    Task,
    TaskSpec,
    ValidationResult,
    WorkerOutput,
)
from ant_nest.storage import Database, EngineLeaseRepository, GoalRepository


class DummyGateway:
    provider_name = "ollama"

    async def complete(self, request: Any, *, context: Any) -> Any:
        raise AssertionError("测试不应调用真实网关")


class StaticExecutor:
    async def execute(self, **kwargs: Any) -> WorkerOutput:
        return WorkerOutput(summary="摘要", content="静态成果", memory_notes=[])


class BlockingQueen:
    def __init__(self, *, block: bool = True) -> None:
        self.block = block
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.plan_calls = 0

    async def plan(
        self, goal: Goal, *, available_tools: Sequence[str] = ()
    ) -> PlanDraft:
        self.plan_calls += 1
        self.started.set()
        if self.block:
            await self.release.wait()
        return PlanDraft(
            summary="计划",
            tasks=[
                TaskSpec(
                    key="T1",
                    title="任务",
                    description="完成任务",
                    acceptance_criteria=["给出成果"],
                    complexity=1,
                )
            ],
        )

    async def review(
        self, goal: Goal, task: Task, artifact: Artifact, *, upstream_context: str = ""
    ) -> ValidationResult:
        return ValidationResult(approved=True, score=95, feedback="通过")

    async def synthesize(
        self, goal: Goal, tasks: Sequence[Task], artifacts: Sequence[Artifact]
    ) -> str:
        return "# 最终交付物\n\n" + "\n\n".join(artifact.content for artifact in artifacts)


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    data: dict[str, Any] = {
        "data_dir": tmp_path / "data",
        "max_tasks": 4,
        "max_task_attempts": 2,
        "max_workers": 1,
        "max_local_workers": 1,
        "max_cloud_workers": 0,
        "allow_cloud_workers": False,
        "routing_mode": "local_only",
        "ollama_model_small": "small-model",
        "scheduler_tick_seconds": 0.05,
        "engine_lease_ttl_seconds": 60,
        "heartbeat_interval_seconds": 15,
    }
    data.update(overrides)
    return Settings(_env_file=None, **data)


def _engine(db: Database, queen: Any, settings: Settings) -> NestEngine:
    router = ModelRouter(
        settings,
        cloud_gateway=None,
        local_gateway=DummyGateway(),  # type: ignore[arg-type]
        local_small_model="small-model",
        local_strong_model=None,
    )
    return NestEngine(
        settings=settings,
        db=db,
        queen=queen,  # type: ignore[arg-type]
        worker_executor=StaticExecutor(),  # type: ignore[arg-type]
        router=router,  # type: ignore[arg-type]
    )


def _goal_create() -> GoalCreate:
    return GoalCreate(prompt="租约测试", title="租约测试", allow_cloud_workers=False)


async def test_second_engine_rejected_while_first_holds_lease(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    db = Database(":memory:")
    await db.initialize()
    try:
        queen_a = BlockingQueen(block=True)
        engine_a = _engine(db, queen_a, settings)
        queen_b = BlockingQueen(block=False)
        engine_b = _engine(db, queen_b, settings)

        task_a = asyncio.create_task(engine_a.run_goal(_goal_create()))
        await asyncio.wait_for(queen_a.started.wait(), timeout=3)
        lease = await EngineLeaseRepository(db).get()
        assert lease is not None
        assert lease.owner_id.startswith("engine-")
        assert lease.expires_at > lease.acquired_at

        with pytest.raises(LeaseError, match="另一个 ANT NEST 引擎"):
            await engine_b.run_goal(_goal_create())
        assert queen_b.plan_calls == 0
        assert len(await GoalRepository(db).list(limit=10)) == 1

        queen_a.release.set()
        result = await asyncio.wait_for(task_a, timeout=5)
        assert result.goal.status is GoalStatus.COMPLETED
        assert "静态成果" in result.final_path.read_text(encoding="utf-8")
        assert await EngineLeaseRepository(db).get() is None

        result_b = await asyncio.wait_for(engine_b.run_goal(_goal_create()), timeout=5)
        assert result_b.goal.status is GoalStatus.COMPLETED
        assert await EngineLeaseRepository(db).get() is None
    finally:
        await db.close()


async def test_lease_released_when_run_is_cancelled(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    db = Database(":memory:")
    await db.initialize()
    try:
        queen = BlockingQueen(block=True)
        engine = _engine(db, queen, settings)
        task = asyncio.create_task(engine.run_goal(_goal_create()))
        await asyncio.wait_for(queen.started.wait(), timeout=3)
        assert await EngineLeaseRepository(db).get() is not None

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await EngineLeaseRepository(db).get() is None

        queen.release.set()
        second = await asyncio.wait_for(engine.run_goal(_goal_create()), timeout=5)
        assert second.goal.status is GoalStatus.COMPLETED
        assert await EngineLeaseRepository(db).get() is None
    finally:
        await db.close()


async def test_heartbeat_renews_lease_while_planning(tmp_path: Path) -> None:
    settings = _settings(tmp_path).model_copy(
        update={"engine_lease_ttl_seconds": 0.5, "heartbeat_interval_seconds": 0.05}
    )
    db = Database(":memory:")
    await db.initialize()
    try:
        queen = BlockingQueen(block=True)
        engine = _engine(db, queen, settings)
        repo = EngineLeaseRepository(db)
        task = asyncio.create_task(engine.run_goal(_goal_create()))
        await asyncio.wait_for(queen.started.wait(), timeout=3)

        first = await repo.get()
        assert first is not None
        await asyncio.sleep(0.2)
        second = await repo.get()
        assert second is not None and second.owner_id == first.owner_id
        assert second.heartbeat_at > first.heartbeat_at
        assert second.expires_at > first.expires_at

        # Longer than the short TTL: only the heartbeat keeps the lease alive.
        await asyncio.sleep(0.5)
        third = await repo.get()
        assert third is not None and third.owner_id == first.owner_id

        queen.release.set()
        result = await asyncio.wait_for(task, timeout=5)
        assert result.goal.status is GoalStatus.COMPLETED
        assert await repo.get() is None
    finally:
        await db.close()


async def test_lease_loss_stops_scheduler(tmp_path: Path) -> None:
    settings = _settings(tmp_path).model_copy(
        update={"engine_lease_ttl_seconds": 0.5, "heartbeat_interval_seconds": 0.05}
    )
    db = Database(":memory:")
    await db.initialize()
    try:
        queen = BlockingQueen(block=True)
        engine = _engine(db, queen, settings)
        task = asyncio.create_task(engine.run_goal(_goal_create()))
        await asyncio.wait_for(queen.started.wait(), timeout=3)

        # Simulate another owner taking over / lease row being removed.
        await db.execute("DELETE FROM engine_leases WHERE name = ?", ("engine",))
        await asyncio.sleep(0.25)
        queen.release.set()
        with pytest.raises(LeaseError, match="引擎租约已丢失"):
            await asyncio.wait_for(task, timeout=5)
        assert await EngineLeaseRepository(db).get() is None
    finally:
        await db.close()
