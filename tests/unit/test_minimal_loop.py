"""Tests for the minimal runnable loop: router, worker executor, engine, CLI wiring."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from ant_nest.cli import main
from ant_nest.config import Settings
from ant_nest.core import NestEngine
from ant_nest.errors import OutputParseError
from ant_nest.providers import (
    DeepSeekProvider,
    FinishReason,
    GatewayContext,
    LLMRequest,
    LLMResponse,
    ResponseFormat,
)
from ant_nest.providers.router import ModelRouter
from ant_nest.schemas import (
    Artifact,
    ArtifactKind,
    ArtifactStatus,
    ExecutionMode,
    Goal,
    GoalCreate,
    GoalStatus,
    LLMPurpose,
    MemoryStatus,
    PlanDraft,
    RouteTier,
    RunStatus,
    Task,
    TaskRun,
    TaskSpec,
    TaskStatus,
    TokenUsage,
    ValidationIssue,
    ValidationResult,
    ValidationVerdict,
    WorkerOutput,
    utc_now,
)
from ant_nest.storage import (
    ArtifactRepository,
    Database,
    GoalRepository,
    MemoryRepository,
    RunRepository,
    TaskRepository,
    ValidationRepository,
)
from ant_nest.workers import WorkerExecutor


class RecordingGateway:
    """Stand-in for LLMGateway: records normalized requests/contexts."""

    def __init__(self, outcomes: Sequence[Any], provider_name: str = "ollama") -> None:
        self._outcomes = list(outcomes)
        self.provider_name = provider_name
        self.calls: list[tuple[LLMRequest, GatewayContext]] = []

    async def complete(
        self, request: LLMRequest, *, context: GatewayContext
    ) -> LLMResponse:
        self.calls.append((request, context))
        if not self._outcomes:
            raise AssertionError("RecordingGateway 没有剩余结果")
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    async def aclose(self) -> None:
        return None


class FakeQueen:
    """Scripted Queen used to isolate engine behaviour from DeepSeek calls."""

    def __init__(self, draft: PlanDraft, *, reject_contents: set[str] | None = None) -> None:
        self.draft = draft
        self.reject_contents = set(reject_contents or ())
        self.plan_calls = 0
        self.reviews: list[tuple[str, str]] = []
        self.synthesize_calls = 0

    async def plan(self, goal: Goal, *, available_tools: Sequence[str] = ()) -> PlanDraft:
        self.plan_calls += 1
        return self.draft

    async def review(
        self, goal: Goal, task: Task, artifact: Artifact, *, upstream_context: str = ""
    ) -> ValidationResult:
        self.reviews.append((task.id, artifact.content))
        if artifact.content in self.reject_contents:
            return ValidationResult(
                approved=False,
                score=30,
                issues=[ValidationIssue(code="unacceptable_content", message="内容不符合要求")],
                feedback="请重写为合格成果",
            )
        return ValidationResult(approved=True, score=95, feedback="通过验收")

    async def synthesize(
        self, goal: Goal, tasks: Sequence[Task], artifacts: Sequence[Artifact],
        *, on_delta: Any = None,
    ) -> str:
        self.synthesize_calls += 1
        return "# 最终交付物\n\n" + "\n\n".join(artifact.content for artifact in artifacts)


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    data: dict[str, Any] = {
        "data_dir": tmp_path / "data",
        "max_tasks": 6,
        "max_task_attempts": 2,
        "max_workers": 2,
        "max_local_workers": 1,
        "max_cloud_workers": 1,
        "allow_cloud_workers": False,
        "routing_mode": "local_first",
        "ollama_model_small": "small-model",
    }
    data.update(overrides)
    return Settings(_env_file=None, **data)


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
        {"summary": summary, "content": content, "memory_notes": list(notes)},
        ensure_ascii=False,
    )


def _two_task_plan() -> PlanDraft:
    return PlanDraft(
        summary="先整理再做结论",
        tasks=[
            TaskSpec(
                key="T1",
                title="资料整理",
                description="整理太阳能的至少三点优势",
                acceptance_criteria=["至少三点优势"],
                priority=60,
                complexity=1,
            ),
            TaskSpec(
                key="T2",
                title="形成结论",
                description="基于 T1 的成果写出结论",
                acceptance_criteria=["包含结论"],
                depends_on=["T1"],
                priority=50,
                complexity=2,
            ),
        ],
    )


def _single_task_plan() -> PlanDraft:
    return PlanDraft(
        summary="单任务计划",
        tasks=[
            TaskSpec(
                key="T1",
                title="唯一任务",
                description="完成任务",
                acceptance_criteria=["完成"],
                complexity=1,
            )
        ],
    )


def _two_independent_plan() -> PlanDraft:
    return PlanDraft(
        summary="两个并行任务",
        tasks=[
            TaskSpec(
                key="A",
                title="任务 A",
                description="完成任务 A",
                acceptance_criteria=["完成 A"],
                complexity=1,
            ),
            TaskSpec(
                key="B",
                title="任务 B",
                description="完成任务 B",
                acceptance_criteria=["完成 B"],
                complexity=1,
            ),
        ],
    )


async def _make_engine(
    tmp_path: Path,
    draft: PlanDraft,
    outcomes: Sequence[Any],
    *,
    reject_contents: set[str] | None = None,
    resource_guard: Any = None,
    progress: Any = None,
    **settings_overrides: Any,
) -> tuple[Database, RecordingGateway, FakeQueen, NestEngine]:
    settings = _settings(tmp_path, **settings_overrides)
    db = Database(":memory:")
    await db.initialize()
    gateway = RecordingGateway(outcomes, provider_name="ollama")
    router = ModelRouter(
        settings,
        cloud_gateway=None,
        local_gateway=gateway,
        local_small_model="small-model",
        local_strong_model=None,
    )
    queen = FakeQueen(draft, reject_contents=reject_contents)
    engine = NestEngine(
        settings=settings,
        db=db,
        queen=queen,  # type: ignore[arg-type]
        worker_executor=WorkerExecutor(settings),
        router=router,  # type: ignore[arg-type]
        resource_guard=resource_guard,
        progress=progress,
    )
    return db, gateway, queen, engine


# ------------------------------------------------------------------ router / executor
def test_model_router_modes_capacity_and_fallbacks(tmp_path: Path) -> None:
    base = _settings(tmp_path)
    local = RecordingGateway([], "ollama")
    cloud = RecordingGateway([], "deepseek")

    def router(**overrides: Any) -> ModelRouter:
        settings = _settings(tmp_path, **overrides)
        return ModelRouter(
            settings,
            cloud_gateway=cloud,  # type: ignore[arg-type]
            local_gateway=local,  # type: ignore[arg-type]
            local_small_model="small-model",
            local_strong_model="strong-model",
        )

    r = router()
    assert r.has_local_worker and r.has_cloud_worker
    assert r.can_route(allow_cloud=False) is True
    route = r.select(complexity=1, allow_cloud=True, local_busy=0, cloud_busy=0)
    assert route is not None and route.tier is RouteTier.LOCAL_SMALL
    assert route.model == "small-model" and route.provider == "ollama" and route.is_local
    route = r.select(complexity=4, allow_cloud=True, local_busy=0, cloud_busy=0)
    assert route is not None and route.tier is RouteTier.LOCAL_STRONG
    assert route.model == "strong-model"
    # Local capacity is full -> cloud fallback under local_first.
    route = r.select(complexity=1, allow_cloud=True, local_busy=1, cloud_busy=0)
    assert route is not None and route.tier is RouteTier.CLOUD
    assert route.model == base.cloud_worker_model and route.provider == "deepseek"
    assert route.is_local is False
    assert r.select(complexity=1, allow_cloud=False, local_busy=1, cloud_busy=0) is None
    assert r.select(complexity=1, allow_cloud=True, local_busy=1, cloud_busy=1) is None

    hybrid = router(routing_mode="hybrid_complex_cloud", cloud_complexity_threshold=4)
    route = hybrid.select(complexity=4, allow_cloud=True, local_busy=0, cloud_busy=0)
    assert route is not None and route.tier is RouteTier.CLOUD
    route = hybrid.select(complexity=3, allow_cloud=True, local_busy=0, cloud_busy=0)
    assert route is not None and route.tier is RouteTier.LOCAL_STRONG
    route = hybrid.select(complexity=4, allow_cloud=True, local_busy=0, cloud_busy=1)
    assert route is not None and route.tier is RouteTier.LOCAL_STRONG

    local_only = router(routing_mode="local_only")
    assert local_only.select(complexity=4, allow_cloud=True, local_busy=1, cloud_busy=0) is None
    route = local_only.select(complexity=4, allow_cloud=True, local_busy=0, cloud_busy=0)
    assert route is not None and route.tier is RouteTier.LOCAL_STRONG

    cloud_only = router(routing_mode="cloud_only_workers")
    route = cloud_only.select(complexity=1, allow_cloud=True, local_busy=0, cloud_busy=0)
    assert route is not None and route.tier is RouteTier.CLOUD
    assert cloud_only.select(complexity=1, allow_cloud=False, local_busy=0, cloud_busy=0) is None

    weak_only = ModelRouter(
        base,
        cloud_gateway=cloud,  # type: ignore[arg-type]
        local_gateway=local,  # type: ignore[arg-type]
        local_small_model="small-model",
        local_strong_model=None,
    )
    route = weak_only.select(complexity=5, allow_cloud=False, local_busy=0, cloud_busy=0)
    assert route is not None and route.tier is RouteTier.LOCAL_SMALL

    no_local = ModelRouter(
        base,
        cloud_gateway=cloud,  # type: ignore[arg-type]
        local_gateway=None,
    )
    assert no_local.can_route(allow_cloud=True) is True
    assert no_local.can_route(allow_cloud=False) is False
    route = no_local.select(complexity=2, allow_cloud=True, local_busy=0, cloud_busy=0)
    assert route is not None and route.tier is RouteTier.CLOUD


async def test_worker_executor_context_parsing_and_bad_output(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    goal = Goal(prompt="目标说明", title="测试目标", constraints=["中文"], acceptance_criteria=["包含结论"])
    now = utc_now()
    task = Task(
        id="tsk_demo",
        goal_id=goal.id,
        plan_key="T2",
        title="形成结论",
        description="基于上游写结论",
        acceptance_criteria=["包含结论"],
        depends_on=["tsk_prev"],
        validation_feedback="上次缺少数据",
        complexity=2,
    )
    run = TaskRun(task_id=task.id, goal_id=goal.id, attempt_no=1, started_at=now, heartbeat_at=now)
    upstream = Artifact(
        goal_id=goal.id,
        task_id="tsk_prev",
        run_id="run_prev",
        kind=ArtifactKind.TASK_OUTPUT,
        title="前置成果",
        content="上游正文-关键数据",
        status=ArtifactStatus.ACCEPTED,
    )
    gateway = RecordingGateway(
        [_response(_worker_json("完成", "T2成果", ["记忆备注"])), _response("not json")],
        "ollama",
    )
    router = ModelRouter(
        settings,
        cloud_gateway=None,
        local_gateway=gateway,  # type: ignore[arg-type]
        local_small_model="small-model",
        local_strong_model=None,
    )
    route = router.select(complexity=2, allow_cloud=False, local_busy=0, cloud_busy=0)
    assert route is not None
    executor = WorkerExecutor(settings)

    output = await executor.execute(
        goal=goal,
        task=task,
        run=run,
        route=route,  # type: ignore[arg-type]
        upstream_artifacts=[upstream],
        memory_notes=["已验证记忆"],
    )

    assert output.summary == "完成"
    assert output.content == "T2成果"
    assert output.memory_notes == ["记忆备注"]
    request, context = gateway.calls[0]
    assert request.model == "small-model"
    assert request.response_format is ResponseFormat.JSON_OBJECT
    assert request.json_schema == WorkerOutput.model_json_schema()
    assert request.thinking is False and request.reasoning_effort is None
    assert request.max_tokens == settings.ollama_max_output_tokens
    assert context.purpose is LLMPurpose.WORKER_EXECUTE
    assert context.task_id == task.id and context.run_id == run.id
    system = request.messages[0].content or ""
    user = request.messages[1].content or ""
    assert "json" in system.lower()
    assert "WorkerOutput" not in system or "memory_notes" in system
    assert "上游正文-关键数据" in user
    assert "已验证记忆" in user
    assert "上次缺少数据" in user
    assert "包含结论" in user
    assert "output_format=markdown" in user

    with pytest.raises(OutputParseError):
        await executor.execute(goal=goal, task=task, run=run, route=route)  # type: ignore[arg-type]


# ------------------------------------------------------------------ engine
async def test_engine_end_to_end_dependencies_memory_and_validation_retry(
    tmp_path: Path,
) -> None:
    db, gateway, queen, engine = await _make_engine(
        tmp_path,
        _two_task_plan(),
        [
            _response(_worker_json("T1摘要", "T1成果正文", ["T1关键结论"])),
            _response(_worker_json("T2草稿", "BAD", ["BAD备注"])),
            _response(_worker_json("T2摘要", "T2成果正文", ["T2关键结论"])),
        ],
        reject_contents={"BAD"},
    )
    try:
        result = await engine.run_goal(
            GoalCreate(prompt="写一份测试报告", title="测试报告", allow_cloud_workers=False)
        )

        assert result.goal.status is GoalStatus.COMPLETED
        assert (result.task_count, result.completed_tasks, result.failed_tasks) == (2, 2, 0)
        assert result.final_path is not None and result.final_path.is_file()
        final_text = result.final_path.read_text(encoding="utf-8")
        assert "# 最终交付物" in final_text
        assert "T1成果正文" in final_text and "T2成果正文" in final_text
        assert "BAD" not in final_text
        assert queen.synthesize_calls == 1

        assert len(gateway.calls) == 3
        requests = [call[0] for call in gateway.calls]
        contexts = [call[1] for call in gateway.calls]
        assert all(ctx.purpose is LLMPurpose.WORKER_EXECUTE for ctx in contexts)
        first_user = requests[0].messages[1].content or ""
        second_user = requests[1].messages[1].content or ""
        third_user = requests[2].messages[1].content or ""
        assert "T1成果正文" not in first_user
        assert "T1成果正文" in second_user
        assert "T1关键结论" in second_user
        assert "上次" not in second_user
        assert "请重写为合格成果" in third_user
        assert "T1成果正文" in third_user and "T1关键结论" in third_user

        goal_id = result.goal.id
        tasks = await TaskRepository(db).list_by_goal(goal_id)
        by_key = {task.plan_key: task for task in tasks}
        assert by_key["T1"].attempts == 1 and by_key["T2"].attempts == 2
        assert all(task.status is TaskStatus.COMPLETED for task in tasks)
        runs = await RunRepository(db).list_by_task(by_key["T2"].id)
        assert [run.attempt_no for run in runs] == [1, 2]
        assert all(run.status is RunStatus.SUCCEEDED for run in runs)
        validations = await ValidationRepository(db).list_by_task(by_key["T2"].id)
        assert [record.verdict for record in validations] == [
            ValidationVerdict.REVISE,
            ValidationVerdict.APPROVED,
        ]
        memory = await MemoryRepository(db).list_by_goal(
            goal_id, statuses=[MemoryStatus.VERIFIED]
        )
        assert {entry.content for entry in memory} == {"T1关键结论", "T2关键结论"}
        artifacts = await ArtifactRepository(db).list_by_goal(goal_id)
        status_values = [artifact.status.value for artifact in artifacts]
        assert status_values.count("accepted") == 2
        assert status_values.count("rejected") == 1
        assert status_values.count("final") == 1
        stored_goal = await GoalRepository(db).get(goal_id)
        assert stored_goal is not None and stored_goal.status is GoalStatus.COMPLETED
        assert stored_goal.final_artifact_id is not None
    finally:
        await db.close()


async def test_single_task_fast_path_skips_extra_synthesis(tmp_path: Path) -> None:
    db, gateway, queen, engine = await _make_engine(
        tmp_path,
        _single_task_plan(),
        [_response(_worker_json("摘要", "已验收成果"))],
    )
    try:
        result = await engine.run_goal(
            GoalCreate(prompt="单任务目标", title="单任务目标", allow_cloud_workers=False)
        )

        assert result.goal.status is GoalStatus.COMPLETED
        assert queen.synthesize_calls == 0
        assert len(gateway.calls) == 1
        assert result.final_path is not None
        assert result.final_path.read_text(encoding="utf-8") == "已验收成果"
    finally:
        await db.close()


async def test_single_task_fast_path_can_be_disabled(tmp_path: Path) -> None:
    db, gateway, queen, engine = await _make_engine(
        tmp_path,
        _single_task_plan(),
        [_response(_worker_json("摘要", "已验收成果"))],
        single_task_fast_synthesis=False,
    )
    try:
        result = await engine.run_goal(
            GoalCreate(prompt="单任务目标", title="单任务目标", allow_cloud_workers=False)
        )

        assert result.goal.status is GoalStatus.COMPLETED
        assert queen.synthesize_calls == 1
        assert result.final_path is not None
        assert "# 最终交付物" in result.final_path.read_text(encoding="utf-8")
    finally:
        await db.close()


async def test_duplicate_memory_notes_are_deduplicated(tmp_path: Path) -> None:
    db, gateway, _, engine = await _make_engine(
        tmp_path,
        _two_task_plan(),
        [
            _response(_worker_json("T1摘要", "T1成果", ["相同的共享结论"])),
            _response(_worker_json("T2摘要", "T2成果", ["相同的共享结论"])),
        ],
    )
    try:
        result = await engine.run_goal(
            GoalCreate(prompt="写一份测试报告", title="测试报告", allow_cloud_workers=False)
        )

        assert result.goal.status is GoalStatus.COMPLETED
        memory = await MemoryRepository(db).list_by_goal(
            result.goal.id, statuses=[MemoryStatus.VERIFIED]
        )
        assert [entry.content for entry in memory] == ["相同的共享结论"]
        second_user = gateway.calls[1][0].messages[1].content or ""
        assert second_user.count("相同的共享结论") == 1
    finally:
        await db.close()


async def test_identical_validated_task_context_hits_result_cache(tmp_path: Path) -> None:
    db, gateway, _, engine = await _make_engine(
        tmp_path,
        _single_task_plan(),
        [_response(_worker_json("摘要", "缓存成果"))],
    )
    try:
        first = await engine.run_goal(
            GoalCreate(prompt="单任务目标", title="单任务目标", allow_cloud_workers=False)
        )
        second = await engine.run_goal(
            GoalCreate(prompt="单任务目标", title="单任务目标", allow_cloud_workers=False)
        )

        assert first.goal.status is GoalStatus.COMPLETED
        assert second.goal.status is GoalStatus.COMPLETED
        assert len(gateway.calls) == 1
        assert engine._cache_stores == 1
        assert engine._cache_hits == 1
        assert second.final_path is not None
        assert second.final_path.read_text(encoding="utf-8") == "缓存成果"
        artifacts = await ArtifactRepository(db).list_by_goal(first.goal.id)
        assert next(a for a in artifacts if a.status is ArtifactStatus.ACCEPTED).summary == "摘要"
    finally:
        await db.close()


async def test_engine_emits_live_statuses_and_partial_events(tmp_path: Path) -> None:
    events: list[Any] = []

    async def sink(event: Any) -> None:
        events.append(event)

    db, gateway, _, engine = await _make_engine(
        tmp_path,
        _two_task_plan(),
        [
            _response(_worker_json("T1摘要", "T1成果正文")),
            _response(_worker_json("T2摘要", "T2成果正文")),
        ],
        progress=sink,
    )
    try:
        result = await engine.run_goal(
            GoalCreate(prompt="写一份测试报告", title="测试报告", allow_cloud_workers=False)
        )

        assert result.goal.status is GoalStatus.COMPLETED
        statuses = [event.status.value for event in events if event.kind == "status"]
        assert "QUEUED" in statuses and "PLANNING" in statuses
        assert "RUNNING" in statuses and "REVIEWING" in statuses
        assert statuses[-1] == "COMPLETED"
        partials = [event for event in events if event.kind == "partial"]
        assert len(partials) == 2
        assert all(event.is_final is False for event in partials)
        assert {event.text for event in partials} == {"T1成果正文", "T2成果正文"}
        assert all(event.status.value == "PARTIAL" for event in partials)
    finally:
        await db.close()


async def test_worker_slot_is_released_while_validation_is_running(tmp_path: Path) -> None:
    db, gateway, queen, engine = await _make_engine(
        tmp_path,
        _two_independent_plan(),
        [
            _response(_worker_json("A摘要", "A成果")),
            _response(_worker_json("B摘要", "B成果")),
        ],
    )
    review_started = asyncio.Event()
    release_review = asyncio.Event()
    second_call_completed = asyncio.Event()
    original_review = queen.review
    original_complete = gateway.complete

    async def gated_review(goal: Goal, task: Task, artifact: Artifact, *, upstream_context: str = ""):
        review_started.set()
        await release_review.wait()
        return await original_review(goal, task, artifact, upstream_context=upstream_context)

    async def tracked_complete(request: LLMRequest, *, context: GatewayContext):
        response = await original_complete(request, context=context)
        if len(gateway.calls) >= 2:
            second_call_completed.set()
        return response

    queen.review = gated_review  # type: ignore[method-assign]
    gateway.complete = tracked_complete  # type: ignore[method-assign]
    run_task = asyncio.create_task(
        engine.run_goal(
            GoalCreate(prompt="两个并行任务", title="两个并行任务", allow_cloud_workers=False)
        )
    )
    try:
        await asyncio.wait_for(review_started.wait(), timeout=2.0)
        await asyncio.wait_for(second_call_completed.wait(), timeout=1.0)
        assert len(gateway.calls) == 2
    finally:
        release_review.set()
    result = await asyncio.wait_for(run_task, timeout=5.0)
    try:
        assert result.goal.status is GoalStatus.COMPLETED
        assert len(gateway.calls) == 2
        assert queen.synthesize_calls == 1
    finally:
        await db.close()


async def test_simple_goal_uses_direct_queen_fast_path(tmp_path: Path) -> None:
    db, gateway, queen, engine = await _make_engine(tmp_path, _single_task_plan(), [])

    async def answer_direct(goal: Goal) -> str:
        return "太阳能清洁且可再生。"

    queen.answer_direct = answer_direct  # type: ignore[attr-defined]
    try:
        result = await engine.run_goal(
            GoalCreate(
                prompt="用三句话说明太阳能的优势",
                title="太阳能优势",
                allow_cloud_workers=False,
            )
        )

        assert result.goal.status is GoalStatus.COMPLETED
        assert result.task_count == 0
        assert result.final_path is not None
        assert result.final_path.read_text(encoding="utf-8") == "太阳能清洁且可再生。"
        assert gateway.calls == []
        assert queen.plan_calls == 0
        assert queen.synthesize_calls == 0
    finally:
        await db.close()


async def test_engine_uses_adaptive_capacity_for_local_dispatch(tmp_path: Path) -> None:
    class _AlwaysAllowedGuard:
        calls = 0

        async def check(self, tier: Any) -> Any:
            self.calls += 1
            return SimpleNamespace(
                allowed=True,
                reason_code="ok",
                reason="ok",
                required_ram_mb=100.0,
                required_vram_mb=100.0,
                snapshot=SimpleNamespace(
                    cpu_percent=5.0,
                    available_ram_mb=4096.0,
                    gpu_available=True,
                    gpu_free_vram_mb=4096.0,
                    gpu_utilization_percent=5.0,
                ),
            )

    guard = _AlwaysAllowedGuard()
    db, gateway, _, engine = await _make_engine(
        tmp_path,
        _single_task_plan(),
        [_response(_worker_json("摘要", "成果"))],
        resource_guard=guard,
    )
    try:
        result = await engine.run_goal(
            GoalCreate(prompt="单任务目标", title="单任务目标", allow_cloud_workers=False)
        )

        assert result.goal.status is GoalStatus.COMPLETED
        assert guard.calls >= 1
        assert len(gateway.calls) == 1
    finally:
        await db.close()


async def test_direct_fast_path_emits_streamed_deltas(tmp_path: Path) -> None:
    events: list[Any] = []

    async def sink(event: Any) -> None:
        events.append(event)

    db, _, queen, engine = await _make_engine(
        tmp_path, _single_task_plan(), [], progress=sink
    )

    async def answer_direct(goal: Goal, *, on_delta: Any = None) -> str:
        assert on_delta is not None
        await on_delta("直接")
        await on_delta("回答")
        return "直接回答"

    queen.answer_direct = answer_direct  # type: ignore[attr-defined]
    try:
        result = await engine.run_goal(
            GoalCreate(
                prompt="用三句话说明太阳能的优势",
                title="太阳能优势",
                allow_cloud_workers=False,
            )
        )

        assert result.goal.status is GoalStatus.COMPLETED
        assert result.final_path is not None
        assert result.final_path.read_text(encoding="utf-8") == "直接回答"
        deltas = [event for event in events if event.kind == "delta"]
        assert [event.text for event in deltas] == ["直接", "回答"]
        assert all(event.is_final is False for event in deltas)
    finally:
        await db.close()


async def test_worker_task_timeout_is_reported_and_limited(tmp_path: Path) -> None:
    db, _, _, engine = await _make_engine(
        tmp_path,
        _single_task_plan(),
        [],
        task_timeout_seconds=0.01,
        max_task_attempts=1,
    )

    async def slow_execute(**kwargs: Any) -> Any:
        await asyncio.sleep(1)
        raise AssertionError("timed-out worker should have been cancelled")

    engine._worker_executor.execute = slow_execute  # type: ignore[method-assign]
    try:
        result = await engine.run_goal(
            GoalCreate(prompt="单任务目标", title="单任务目标", allow_cloud_workers=False)
        )

        assert result.goal.status is GoalStatus.FAILED
        assert result.goal.error_code == "task_timeout"
        task = (await TaskRepository(db).list_by_goal(result.goal.id))[0]
        assert task.status is TaskStatus.FAILED and task.attempts == 1
    finally:
        await db.close()


async def test_partial_results_can_complete_with_independent_task(tmp_path: Path) -> None:
    db, _, _, engine = await _make_engine(
        tmp_path,
        _two_independent_plan(),
        [
            _response(_worker_json("A摘要", "BAD")),
            _response(_worker_json("B摘要", "独立成果")),
        ],
        reject_contents={"BAD"},
        allow_partial_results=True,
        max_task_attempts=1,
    )
    try:
        result = await engine.run_goal(
            GoalCreate(prompt="两个并行任务", title="两个并行任务", allow_cloud_workers=False)
        )

        assert result.goal.status is GoalStatus.COMPLETED
        tasks = await TaskRepository(db).list_by_goal(result.goal.id)
        assert sorted(task.status.value for task in tasks) == ["completed", "failed"]
        assert result.final_path is not None
        final_text = result.final_path.read_text(encoding="utf-8")
        assert "独立成果" in final_text and "部分交付" in final_text
    finally:
        await db.close()


async def test_engine_retries_unparseable_worker_output(tmp_path: Path) -> None:
    db, gateway, queen, engine = await _make_engine(
        tmp_path,
        _single_task_plan(),
        [_response("not json at all"), _response(_worker_json("摘要", "正确成果"))],
        max_task_attempts=2,
    )
    try:
        result = await engine.run_goal(
            GoalCreate(prompt="单任务目标", title="单任务目标", allow_cloud_workers=False)
        )

        assert result.goal.status is GoalStatus.COMPLETED
        assert result.task_count == 1 and result.completed_tasks == 1
        assert len(gateway.calls) == 2
        second_user = gateway.calls[1][0].messages[1].content or ""
        assert "上一次输出不符合要求" in second_user
        task = (await TaskRepository(db).list_by_goal(result.goal.id))[0]
        assert task.attempts == 2 and task.status is TaskStatus.COMPLETED
        runs = await RunRepository(db).list_by_task(task.id)
        assert [run.status for run in runs] == [RunStatus.FAILED, RunStatus.SUCCEEDED]
        artifacts = await ArtifactRepository(db).list_by_goal(result.goal.id)
        assert sorted(artifact.status.value for artifact in artifacts) == ["accepted", "final"]
    finally:
        await db.close()


async def test_engine_fails_fast_when_validation_attempts_exhausted(
    tmp_path: Path,
) -> None:
    db, gateway, queen, engine = await _make_engine(
        tmp_path,
        _single_task_plan(),
        [_response(_worker_json("坏摘要", "BAD"))],
        reject_contents={"BAD"},
        max_task_attempts=1,
    )
    try:
        result = await engine.run_goal(
            GoalCreate(prompt="单任务目标", title="单任务目标", allow_cloud_workers=False)
        )

        assert result.goal.status is GoalStatus.FAILED
        assert result.goal.error_code == "validation_failed"
        assert result.final_path is None
        assert result.task_count == 1 and result.failed_tasks == 1
        assert queen.synthesize_calls == 0
        assert len(gateway.calls) == 1
        task = (await TaskRepository(db).list_by_goal(result.goal.id))[0]
        assert task.status is TaskStatus.FAILED and task.attempts == 1
        artifacts = await ArtifactRepository(db).list_by_goal(result.goal.id)
        assert [artifact.status for artifact in artifacts] == [ArtifactStatus.REJECTED]
    finally:
        await db.close()


async def test_engine_no_worker_route_fails_before_planning(tmp_path: Path) -> None:
    settings = _settings(tmp_path, allow_cloud_workers=False)
    db = Database(":memory:")
    await db.initialize()
    queen = FakeQueen(_single_task_plan())
    router = ModelRouter(settings, cloud_gateway=None, local_gateway=None)
    engine = NestEngine(
        settings=settings,
        db=db,
        queen=queen,  # type: ignore[arg-type]
        worker_executor=WorkerExecutor(settings),
        router=router,  # type: ignore[arg-type]
    )
    try:
        result = await engine.run_goal(
            GoalCreate(prompt="目标", title="目标", allow_cloud_workers=False)
        )
        assert result.goal.status is GoalStatus.FAILED
        assert result.goal.error_code == "no_worker_route"
        assert queen.plan_calls == 0
        assert result.task_count == 0
    finally:
        await db.close()


# ------------------------------------------------------------------ CLI wiring
def test_cli_run_requires_deepseek_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env_file = tmp_path / "test.env"
    env_file.write_text(
        f"ANT_DATA_DIR={(tmp_path / 'data').as_posix()}\n", encoding="utf-8"
    )

    exit_code = main(["--env-file", str(env_file), "run", "测试目标"])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "无法启动" in captured.err
    assert "DEEPSEEK_API_KEY" in captured.err
    assert "Traceback" not in captured.err


def test_cli_parser_lists_run_command() -> None:
    from ant_nest.cli import build_parser

    parser = build_parser()
    assert isinstance(parser, argparse.ArgumentParser)
    help_text = parser.format_help()
    assert "run" in help_text and "doctor" in help_text


def test_cli_run_end_to_end_with_mock_http(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Full `ant-nest run` path with MockTransport-backed DeepSeek provider."""
    plan_json = json.dumps(
        {
            "summary": "一步完成",
            "tasks": [
                {
                    "key": "T1",
                    "title": "说明太阳能优势",
                    "description": "用一句话说明太阳能的优势",
                    "acceptance_criteria": ["提到至少一个优势"],
                    "complexity": 1,
                }
            ],
        },
        ensure_ascii=False,
    )
    worker_json = _worker_json("完成", "太阳能清洁且可再生。", ["太阳能清洁可再生"])
    review_json = json.dumps(
        {"approved": True, "score": 95, "issues": [], "feedback": "通过验收"},
        ensure_ascii=False,
    )
    seen_purposes: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        system = body["messages"][0]["content"]
        if "规划者" in system:
            content, kind = plan_json, "plan"
        elif "验收者" in system:
            content, kind = review_json, "review"
        elif "最终综合者" in system:
            content, kind = "# 最终交付物\n\n太阳能清洁且可再生。", "synthesis"
        else:
            content, kind = worker_json, "worker"
        seen_purposes.append(kind)
        return httpx.Response(
            200,
            json={
                "id": f"chatcmpl-{kind}",
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            },
        )

    def fake_from_settings(
        cls: type[DeepSeekProvider], settings: Settings, *, transport: Any = None
    ) -> DeepSeekProvider:
        return DeepSeekProvider(
            api_key=settings.require_deepseek_api_key(),
            base_url=settings.deepseek_base_url,
            transport=httpx.MockTransport(handler),
        )

    monkeypatch.setattr(DeepSeekProvider, "from_settings", classmethod(fake_from_settings))
    env_file = tmp_path / "test.env"
    data_dir = tmp_path / "data"
    env_file.write_text(
        "\n".join(
            [
                f"ANT_DATA_DIR={data_dir.as_posix()}",
                "ANT_LOG_TO_CONSOLE=false",
                "DEEPSEEK_API_KEY=sk-cli-test-1234567890",
                "ANT_OLLAMA_MODEL_SMALL=",
                "ANT_OLLAMA_MODEL_STRONG=",
                "ANT_ALLOW_CLOUD_WORKERS=true",
                "ANT_MAX_TASKS=4",
                "ANT_SINGLE_TASK_FAST_SYNTHESIS=false",
                "ANT_FAST_PATH_ENABLED=false",
            ]
        ),
        encoding="utf-8",
    )

    exit_code = main(["--env-file", str(env_file), "run", "用一句话说明太阳能的优势"])
    captured = capsys.readouterr()

    assert exit_code == 0, captured.err
    assert "目标完成" in captured.out
    assert "任务：1/1 完成" in captured.out
    assert "最终交付物：" in captured.out
    assert seen_purposes == ["plan", "worker", "review", "synthesis"]
    finals = list((data_dir / "outputs").glob("*/final.md"))
    assert len(finals) == 1
    assert "太阳能清洁且可再生" in finals[0].read_text(encoding="utf-8")
    assert (data_dir / "ant_nest.db").is_file()


async def test_balanced_mode_uses_local_gate_and_local_merge(tmp_path: Path) -> None:
    body_one = "太阳能优势包括清洁、可再生、无燃料成本，适合分布式发电和建筑屋顶。"
    db, _, queen, engine = await _make_engine(
        tmp_path,
        _two_task_plan(),
        [_response(_worker_json("优势摘要", body_one))],
        execution_mode="balanced",
    )
    try:
        result = await engine.run_goal(
            GoalCreate(prompt="请整理太阳能优势并形成结论", title="太阳能报告", allow_cloud_workers=False)
        )

        assert result.goal.execution_mode is ExecutionMode.BALANCED
        assert result.goal.status is GoalStatus.COMPLETED
        assert queen.plan_calls == 0
        assert queen.reviews == []
        assert queen.synthesize_calls == 0
        assert result.final_path is not None
        text = result.final_path.read_text(encoding="utf-8")
        assert body_one in text
        assert result.goal.api_call_budget == 2
    finally:
        await db.close()


async def test_deep_mode_uses_local_merge_for_multiple_accepted_tasks(tmp_path: Path) -> None:
    body_one = "太阳能优势包括清洁、可再生、无燃料成本，适合分布式发电和建筑屋顶。"
    body_two = "综合来看，太阳能适合住宅、园区与分布式电站，但需要储能和政策支持才能稳定供电。"
    db, _, queen, engine = await _make_engine(
        tmp_path,
        _two_independent_plan(),
        [
            _response(_worker_json("优势摘要", body_one)),
            _response(_worker_json("结论摘要", body_two)),
        ],
        execution_mode="deep",
    )
    try:
        result = await engine.run_goal(
            GoalCreate(prompt="请整理太阳能优势并形成结论", title="太阳能报告", allow_cloud_workers=False)
        )
        assert result.goal.execution_mode is ExecutionMode.DEEP
        assert result.goal.status is GoalStatus.COMPLETED
        assert queen.plan_calls == 1
        assert queen.reviews == []
        assert queen.synthesize_calls == 0
        text = result.final_path.read_text(encoding="utf-8")
        assert "# 太阳能报告" in text and body_one in text and body_two in text
        assert result.goal.api_call_budget == 3
    finally:
        await db.close()


async def test_balanced_mode_asks_cloud_review_for_code_task(tmp_path: Path) -> None:
    code = "```python\ndef add(a, b):\n    return a + b\n```\n示例和三个断言测试均满足要求。"
    draft = PlanDraft(
        summary="代码任务",
        tasks=[TaskSpec(
            key="T1", title="编写 Python 函数", description="请写一个 Python 函数 add 并给出断言测试",
            acceptance_criteria=["函数正确", "有断言测试"], complexity=2,
        )],
    )
    db, _, queen, engine = await _make_engine(
        tmp_path, draft, [_response(_worker_json("实现", code))], execution_mode="balanced",
    )
    try:
        result = await engine.run_goal(
            GoalCreate(prompt="请写一个 Python 函数", title="代码任务", allow_cloud_workers=False)
        )
        assert result.goal.status is GoalStatus.COMPLETED
        assert len(queen.reviews) == 1
        assert queen.synthesize_calls == 0
    finally:
        await db.close()


async def test_fast_mode_uses_one_direct_call_even_with_code_words(tmp_path: Path) -> None:
    db, _, queen, engine = await _make_engine(
        tmp_path, _single_task_plan(), [], execution_mode="fast",
    )

    async def answer_direct(goal: Goal) -> str:
        return "FAST 模式的直接回答"

    queen.answer_direct = answer_direct  # type: ignore[attr-defined]
    try:
        result = await engine.run_goal(
            GoalCreate(
                prompt="请写一个 Python 函数，这是一段比较长的说明但 FAST 不启动复杂蚁群",
                title="FAST 直答",
                allow_cloud_workers=False,
            )
        )
        assert result.goal.execution_mode is ExecutionMode.FAST
        assert result.goal.status is GoalStatus.COMPLETED
        assert queen.plan_calls == 0
        assert queen.reviews == []
        assert queen.synthesize_calls == 0
        assert result.final_path is not None
        assert result.final_path.read_text(encoding="utf-8") == "FAST 模式的直接回答"
        assert result.goal.api_call_budget == 1
    finally:
        await db.close()
