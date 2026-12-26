"""Tests for budget pause/resume, crash recovery, cancellation and control CLI."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from ant_nest.cli import build_parser, main
from ant_nest.config import Settings, load_settings
from ant_nest.core import NestEngine
from ant_nest.core.control import cancel_goal
from ant_nest.errors import BudgetExceededError
from ant_nest.providers import (
    FinishReason,
    GatewayContext,
    LLMRequest,
    LLMResponse,
)
from ant_nest.providers.router import ModelRouter
from ant_nest.schemas import (
    Artifact,
    ArtifactStatus,
    Goal,
    GoalCreate,
    GoalStatus,
    LLMPurpose,
    MemoryStatus,
    PlanDraft,
    RunStatus,
    Task,
    TaskRun,
    TaskSpec,
    TaskStatus,
    TokenUsage,
    ValidationResult,
    utc_now,
)
from ant_nest.storage import (
    ArtifactRepository,
    BudgetReservation,
    Database,
    GoalRepository,
    MemoryRepository,
    ReservationRepository,
    ReservationStatus,
    RunRepository,
    TaskRepository,
)
from ant_nest.workers import WorkerExecutor

ROOT = Path(__file__).resolve().parents[2]


class RecordingGateway:
    def __init__(self, outcomes: Sequence[Any], provider_name: str = "ollama") -> None:
        self._outcomes = list(outcomes)
        self.provider_name = provider_name
        self.calls: list[tuple[LLMRequest, GatewayContext]] = []

    async def complete(self, request: LLMRequest, *, context: GatewayContext) -> LLMResponse:
        self.calls.append((request, context))
        if not self._outcomes:
            raise AssertionError("RecordingGateway 没有剩余结果")
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    async def aclose(self) -> None:
        return None


class FlakyQueen:
    def __init__(
        self,
        draft: PlanDraft,
        *,
        fail_plan_times: int = 0,
        fail_review_times: int = 0,
        fail_synthesize_times: int = 0,
    ) -> None:
        self.draft = draft
        self.fail_plan_times = fail_plan_times
        self.fail_review_times = fail_review_times
        self.fail_synthesize_times = fail_synthesize_times
        self.plan_calls = 0
        self.review_calls = 0
        self.synthesize_calls = 0
        self.reviews: list[tuple[str, str]] = []

    async def plan(self, goal: Goal, *, available_tools: Sequence[str] = ()) -> PlanDraft:
        self.plan_calls += 1
        if self.plan_calls <= self.fail_plan_times:
            raise BudgetExceededError("测试预算不足（规划）")
        return self.draft

    async def review(
        self, goal: Goal, task: Task, artifact: Artifact, *, upstream_context: str = ""
    ) -> ValidationResult:
        self.review_calls += 1
        self.reviews.append((task.id, artifact.content))
        if self.review_calls <= self.fail_review_times:
            raise BudgetExceededError("测试预算不足（验收）")
        return ValidationResult(approved=True, score=95, feedback="通过验收")

    async def synthesize(
        self, goal: Goal, tasks: Sequence[Task], artifacts: Sequence[Artifact]
    ) -> str:
        self.synthesize_calls += 1
        if self.synthesize_calls <= self.fail_synthesize_times:
            raise BudgetExceededError("测试预算不足（综合）")
        return "# 最终交付物\n\n" + "\n\n".join(artifact.content for artifact in artifacts)


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    data: dict[str, Any] = {
        "data_dir": tmp_path / "data",
        "max_tasks": 4,
        "max_task_attempts": 2,
        "max_workers": 2,
        "max_local_workers": 1,
        "max_cloud_workers": 1,
        "allow_cloud_workers": False,
        "routing_mode": "local_first",
        "ollama_model_small": "small-model",
        "scheduler_tick_seconds": 0.05,
        "single_task_fast_synthesis": False,
    }
    data.update(overrides)
    return Settings(_env_file=None, **data)


def _plan() -> PlanDraft:
    return PlanDraft(
        summary="单任务计划",
        tasks=[
            TaskSpec(
                key="T1",
                title="完成一项任务",
                description="完成指定任务并给出成果",
                acceptance_criteria=["给出成果"],
                complexity=1,
            )
        ],
    )


def _goal_create() -> GoalCreate:
    return GoalCreate(
        prompt="测试目标", title="测试目标", budget_usd=Decimal("0.50"), allow_cloud_workers=False
    )


def _response(content: str) -> LLMResponse:
    return LLMResponse(
        provider="ollama",
        model="small-model",
        content=content,
        finish_reason=FinishReason.STOP,
        usage=TokenUsage(input_tokens=5, output_tokens=3),
        latency_ms=1,
    )


def _worker_json(summary: str, content: str, notes: Sequence[str] = ()) -> str:
    return json.dumps(
        {"summary": summary, "content": content, "memory_notes": list(notes)}, ensure_ascii=False
    )


async def _make_engine(
    tmp_path: Path, queen: FlakyQueen, outcomes: Sequence[Any], **overrides: Any
) -> tuple[Database, RecordingGateway, NestEngine]:
    settings = _settings(tmp_path, **overrides)
    db = Database(":memory:")
    await db.initialize()
    gateway = RecordingGateway(outcomes)
    router = ModelRouter(
        settings,
        cloud_gateway=None,
        local_gateway=gateway,  # type: ignore[arg-type]
        local_small_model="small-model",
        local_strong_model=None,
    )
    engine = NestEngine(
        settings=settings,
        db=db,
        queen=queen,  # type: ignore[arg-type]
        worker_executor=WorkerExecutor(settings),
        router=router,  # type: ignore[arg-type]
    )
    return db, gateway, engine


async def test_plan_budget_pause_then_resume_replans(tmp_path: Path) -> None:
    queen = FlakyQueen(_plan(), fail_plan_times=1)
    db, gateway, engine = await _make_engine(
        tmp_path, queen, [_response(_worker_json("摘要", "最终成果"))]
    )
    try:
        first = await engine.run_goal(_goal_create())
        assert first.goal.status is GoalStatus.PAUSED
        assert first.goal.error_code == "budget_exceeded"
        assert "规划" in (first.goal.pause_reason or "")
        assert first.final_path is None
        assert await TaskRepository(db).list_by_goal(first.goal.id) == []
        assert gateway.calls == []

        second = await engine.resume_goal(first.goal.id, add_budget_usd=Decimal("1.00"))
        assert second.goal.status is GoalStatus.COMPLETED
        assert second.final_path is not None and second.final_path.is_file()
        assert queen.plan_calls == 2
        stored = await GoalRepository(db).get(first.goal.id)
        assert stored is not None and stored.status is GoalStatus.COMPLETED
        assert stored.budget_usd == Decimal("1.50")
        tasks = await TaskRepository(db).list_by_goal(first.goal.id)
        assert len(tasks) == 1 and tasks[0].status is TaskStatus.COMPLETED
    finally:
        await db.close()


async def test_worker_budget_pause_rolls_back_attempt_and_resume_completes(tmp_path: Path) -> None:
    queen = FlakyQueen(_plan())
    db, gateway, engine = await _make_engine(
        tmp_path,
        queen,
        [
            BudgetExceededError("测试预算不足（工蚁）"),
            _response(_worker_json("摘要", "最终成果", ["工蚁备注"])),
        ],
    )
    try:
        first = await engine.run_goal(_goal_create())
        assert first.goal.status is GoalStatus.PAUSED
        assert first.goal.error_code == "budget_exceeded"
        assert "工蚁" in (first.goal.pause_reason or "")
        tasks = await TaskRepository(db).list_by_goal(first.goal.id)
        assert len(tasks) == 1
        assert tasks[0].status is TaskStatus.READY and tasks[0].attempts == 0
        assert await RunRepository(db).list_by_task(tasks[0].id) == []

        second = await engine.resume_goal(first.goal.id)
        assert second.goal.status is GoalStatus.COMPLETED
        assert second.final_path is not None
        assert "最终成果" in second.final_path.read_text(encoding="utf-8")
        tasks = await TaskRepository(db).list_by_goal(first.goal.id)
        assert tasks[0].status is TaskStatus.COMPLETED and tasks[0].attempts == 1
        runs = await RunRepository(db).list_by_task(tasks[0].id)
        assert len(runs) == 1 and runs[0].status is RunStatus.SUCCEEDED
        assert len(gateway.calls) == 2
    finally:
        await db.close()


async def test_review_pause_resume_uses_existing_draft_and_proposed_memory(tmp_path: Path) -> None:
    queen = FlakyQueen(_plan(), fail_review_times=1)
    db, gateway, engine = await _make_engine(
        tmp_path, queen, [_response(_worker_json("摘要", "评审中的成果", ["已验证备注"]))]
    )
    try:
        first = await engine.run_goal(_goal_create())
        assert first.goal.status is GoalStatus.PAUSED
        assert "验收" in (first.goal.pause_reason or "")
        tasks = await TaskRepository(db).list_by_goal(first.goal.id)
        assert tasks[0].status is TaskStatus.VALIDATING and tasks[0].attempts == 1
        assert len(gateway.calls) == 1
        runs = await RunRepository(db).list_by_task(tasks[0].id)
        assert len(runs) == 1 and runs[0].status is RunStatus.SUCCEEDED
        drafts = await ArtifactRepository(db).list_by_goal(
            first.goal.id, statuses=[ArtifactStatus.DRAFT]
        )
        assert len(drafts) == 1
        proposed = await MemoryRepository(db).list_by_goal(
            first.goal.id, statuses=[MemoryStatus.PROPOSED]
        )
        assert {entry.content for entry in proposed} == {"已验证备注"}

        second = await engine.resume_goal(first.goal.id)
        assert second.goal.status is GoalStatus.COMPLETED
        tasks = await TaskRepository(db).list_by_goal(first.goal.id)
        assert tasks[0].status is TaskStatus.COMPLETED and tasks[0].attempts == 1
        # The existing draft was validated; no new worker/provider call was needed.
        assert len(gateway.calls) == 1
        assert queen.review_calls == 2
        verified = await MemoryRepository(db).list_by_goal(
            first.goal.id, statuses=[MemoryStatus.VERIFIED]
        )
        assert {entry.content for entry in verified} == {"已验证备注"}
        assert (
            await ArtifactRepository(db).list_by_goal(
                first.goal.id, statuses=[ArtifactStatus.DRAFT]
            )
            == []
        )
        assert second.final_path is not None
    finally:
        await db.close()


async def test_synthesis_budget_pause_then_resume_does_not_rerun_workers(tmp_path: Path) -> None:
    queen = FlakyQueen(_plan(), fail_synthesize_times=1)
    db, gateway, engine = await _make_engine(
        tmp_path, queen, [_response(_worker_json("摘要", "综合前成果"))]
    )
    try:
        first = await engine.run_goal(_goal_create())
        assert first.goal.status is GoalStatus.PAUSED
        assert "综合" in (first.goal.pause_reason or "")
        tasks = await TaskRepository(db).list_by_goal(first.goal.id)
        assert tasks[0].status is TaskStatus.COMPLETED
        assert len(gateway.calls) == 1 and queen.synthesize_calls == 1

        second = await engine.resume_goal(first.goal.id)
        assert second.goal.status is GoalStatus.COMPLETED
        assert queen.synthesize_calls == 2
        assert len(gateway.calls) == 1
        assert second.final_path is not None
        assert "综合前成果" in second.final_path.read_text(encoding="utf-8")
    finally:
        await db.close()


async def test_resume_recovers_interrupted_running_task_and_run(tmp_path: Path) -> None:
    queen = FlakyQueen(_plan())
    db, gateway, engine = await _make_engine(
        tmp_path, queen, [_response(_worker_json("摘要", "恢复成果"))]
    )
    try:
        goal = await GoalRepository(db).create(
            Goal(
                prompt="崩溃恢复",
                title="崩溃恢复",
                budget_usd=Decimal("1.00"),
                allow_cloud_workers=False,
                status=GoalStatus.RUNNING,
                plan_version=1,
            )
        )
        task = Task(
            goal_id=goal.id,
            plan_key="T1",
            title="中断任务",
            description="完成后报告",
            acceptance_criteria=["完成"],
            status=TaskStatus.RUNNING,
            attempts=1,
            max_attempts=2,
        )
        await TaskRepository(db).create(task)
        old_run = TaskRun(
            task_id=task.id,
            goal_id=goal.id,
            attempt_no=1,
            status=RunStatus.RUNNING,
            started_at=utc_now(),
            heartbeat_at=utc_now(),
        )
        await RunRepository(db).create(old_run)

        result = await engine.resume_goal(goal.id)

        assert result.goal.status is GoalStatus.COMPLETED
        assert queen.plan_calls == 0
        tasks = await TaskRepository(db).list_by_goal(goal.id)
        assert tasks[0].status is TaskStatus.COMPLETED and tasks[0].attempts == 1
        runs = await RunRepository(db).list_by_task(task.id)
        assert len(runs) == 1
        assert runs[0].attempt_no == 1 and runs[0].status is RunStatus.SUCCEEDED
        assert runs[0].id != old_run.id
        assert result.final_path is not None and result.final_path.is_file()
    finally:
        await db.close()


async def test_cancel_goal_cancels_tasks_runs_and_releases_reservations(tmp_path: Path) -> None:
    db = Database(":memory:")
    await db.initialize()
    try:
        goal = await GoalRepository(db).create(
            Goal(prompt="取消测试", title="取消测试", budget_usd=Decimal("1.00"), status=GoalStatus.RUNNING)
        )
        task = Task(
            goal_id=goal.id,
            plan_key="T1",
            title="任务",
            description="desc",
            acceptance_criteria=["完成"],
            status=TaskStatus.RUNNING,
            attempts=1,
            max_attempts=2,
        )
        await TaskRepository(db).create(task)
        run = TaskRun(
            task_id=task.id,
            goal_id=goal.id,
            attempt_no=1,
            status=RunStatus.RUNNING,
            started_at=utc_now(),
            heartbeat_at=utc_now(),
        )
        await RunRepository(db).create(run)
        reservation = BudgetReservation(
            goal_id=goal.id,
            purpose=LLMPurpose.QUEEN_PLAN,
            amount_usd=Decimal("0.01"),
            amount_tokens=100,
        )
        await ReservationRepository(db).create(reservation)

        cancelled = await cancel_goal(db, goal.id)

        assert cancelled.status is GoalStatus.CANCELLED
        assert cancelled.cancel_requested is True and cancelled.finished_at is not None
        stored = await GoalRepository(db).get(goal.id)
        assert stored is not None and stored.status is GoalStatus.CANCELLED
        tasks = await TaskRepository(db).list_by_goal(goal.id)
        assert tasks[0].status is TaskStatus.CANCELLED
        runs = await RunRepository(db).list_by_task(task.id)
        assert runs[0].status is RunStatus.CANCELLED
        reservations = await ReservationRepository(db).list_by_goal(goal.id)
        assert reservations[0].status is ReservationStatus.RELEASED
        # Cancellation is idempotent.
        again = await cancel_goal(db, goal.id)
        assert again.status is GoalStatus.CANCELLED
    finally:
        await db.close()


async def _seed_paused_goal(settings: Settings) -> str:
    db = Database(settings.db_path)
    await db.initialize()
    try:
        goal = await GoalRepository(db).create(
            Goal(
                prompt="状态测试",
                title="状态测试",
                budget_usd=Decimal("2.00"),
                status=GoalStatus.PAUSED,
                pause_reason="预算不足：测试",
                error_code="budget_exceeded",
                error_message="测试预算不足",
            )
        )
        await TaskRepository(db).create(
            Task(
                goal_id=goal.id,
                plan_key="T1",
                title="等待任务",
                description="desc",
                acceptance_criteria=["完成"],
                status=TaskStatus.PENDING,
            )
        )
        return goal.id
    finally:
        await db.close()


async def _goal_status(settings: Settings, goal_id: str) -> GoalStatus:
    db = Database(settings.db_path)
    await db.initialize()
    try:
        stored = await GoalRepository(db).get(goal_id)
        assert stored is not None
        return stored.status
    finally:
        await db.close()


def test_cli_status_and_cancel_paused_goal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env_file = tmp_path / "test.env"
    env_file.write_text(
        "\n".join(
            [
                f"ANT_DATA_DIR={(tmp_path / 'data').as_posix()}",
                f"ANT_PRICING_FILE={(ROOT / 'config' / 'pricing.json').as_posix()}",
                "ANT_LOG_TO_CONSOLE=false",
            ]
        ),
        encoding="utf-8",
    )
    settings = load_settings(env_file=str(env_file))
    goal_id = asyncio.run(_seed_paused_goal(settings))

    status_code = main(["--env-file", str(env_file), "status", goal_id])
    status_out = capsys.readouterr().out
    assert status_code == 0
    assert "状态测试" in status_out
    assert "状态：paused" in status_out
    assert "预算不足：测试" in status_out
    assert "任务：1 个（pending=1）" in status_out

    cancel_code = main(["--env-file", str(env_file), "cancel", goal_id])
    cancel_out = capsys.readouterr().out
    assert cancel_code == 0
    assert "目标已取消" in cancel_out
    assert asyncio.run(_goal_status(settings, goal_id)) is GoalStatus.CANCELLED

    after_code = main(["--env-file", str(env_file), "status", goal_id])
    after_out = capsys.readouterr().out
    assert after_code == 0
    assert "状态：cancelled" in after_out


def test_cli_resume_paused_goal_requires_deepseek_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env_file = tmp_path / "test.env"
    env_file.write_text(
        f"ANT_DATA_DIR={(tmp_path / 'data').as_posix()}\n", encoding="utf-8"
    )
    settings = load_settings(env_file=str(env_file))
    goal_id = asyncio.run(_seed_paused_goal(settings))

    exit_code = main(["--env-file", str(env_file), "resume", goal_id])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "无法启动" in captured.err
    assert "DEEPSEEK_API_KEY" in captured.err
    assert "Traceback" not in captured.err


def test_cli_help_lists_control_commands() -> None:
    help_text = build_parser().format_help()
    for command in ("run", "resume", "status", "cancel"):
        assert command in help_text
