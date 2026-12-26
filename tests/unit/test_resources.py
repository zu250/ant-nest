"""Tests for resource sampling, resource admission and engine integration."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from ant_nest.config import Settings
from ant_nest.core import NestEngine
from ant_nest.providers import FinishReason, GatewayContext, LLMRequest, LLMResponse
from ant_nest.providers.router import ModelRouter
from ant_nest.resources import (
    ResourceDecision,
    ResourceGuard,
    ResourceMonitor,
    ResourceSnapshot,
)
from ant_nest.schemas import (
    Artifact,
    Goal,
    GoalCreate,
    GoalStatus,
    PlanDraft,
    RouteTier,
    Task,
    TaskSpec,
    TokenUsage,
    ValidationResult,
    utc_now,
)
from ant_nest.storage import Database
from ant_nest.workers import WorkerExecutor


class FakeSampler:
    def __init__(self, snapshots: Sequence[ResourceSnapshot]) -> None:
        self._snapshots = list(snapshots)
        self.calls = 0
        self.closed = False

    async def sample(self) -> ResourceSnapshot:
        self.calls += 1
        if not self._snapshots:
            raise AssertionError("FakeSampler 没有剩余快照")
        if len(self._snapshots) == 1:
            return self._snapshots[0]
        return self._snapshots.pop(0)

    async def aclose(self) -> None:
        self.closed = True


class FailingSampler:
    def __init__(self) -> None:
        self.calls = 0

    async def sample(self) -> ResourceSnapshot:
        self.calls += 1
        raise RuntimeError("sampler exploded")

    async def aclose(self) -> None:
        return None


class ManualClock:
    def __init__(self) -> None:
        self.current = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.current

    def advance(self, seconds: float) -> None:
        self.current += timedelta(seconds=seconds)


class TickingClock:
    def __init__(self, step_seconds: float = 1.0) -> None:
        self.current = datetime(2026, 1, 1, tzinfo=timezone.utc)
        self.step = step_seconds

    def __call__(self) -> datetime:
        self.current += timedelta(seconds=self.step)
        return self.current


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    data: dict[str, Any] = {
        "data_dir": tmp_path / "data",
        "max_tasks": 4,
        "max_task_attempts": 2,
        "max_workers": 2,
        "max_local_workers": 1,
        "max_cloud_workers": 1,
        "allow_cloud_workers": True,
        "routing_mode": "local_first",
        "ollama_model_small": "small-model",
        "scheduler_tick_seconds": 0.05,
        "resource_sample_interval_seconds": 2.0,
    }
    data.update(overrides)
    return Settings(_env_file=None, **data)


def _snapshot(
    *,
    cpu: float = 10.0,
    ram: float = 8192.0,
    gpu: bool = True,
    free: float = 5000.0,
    total: float = 6000.0,
    error: str | None = None,
) -> ResourceSnapshot:
    return ResourceSnapshot(
        timestamp=utc_now(),
        cpu_percent=cpu,
        available_ram_mb=ram,
        gpu_index=0,
        gpu_available=gpu,
        gpu_name="FakeGPU" if gpu else None,
        gpu_free_vram_mb=free if gpu else None,
        gpu_total_vram_mb=total if gpu else None,
        gpu_error=error,
    )


# ------------------------------------------------------------------ snapshot schema
def test_resource_snapshot_validation() -> None:
    valid = _snapshot()
    assert valid.gpu_available is True
    unavailable = _snapshot(gpu=False, error="no driver")
    assert unavailable.gpu_free_vram_mb is None

    with pytest.raises(ValueError):
        _snapshot(cpu=101.0)
    with pytest.raises(ValueError):
        ResourceSnapshot(
            cpu_percent=5, available_ram_mb=100, gpu_available=True,
            gpu_free_vram_mb=None, gpu_total_vram_mb=1000,
        )
    with pytest.raises(ValueError):
        ResourceSnapshot(
            cpu_percent=5, available_ram_mb=100, gpu_available=False,
            gpu_free_vram_mb=10, gpu_total_vram_mb=1000,
        )
    with pytest.raises(ValueError):
        ResourceSnapshot(
            cpu_percent=5, available_ram_mb=100, gpu_available=True,
            gpu_free_vram_mb=1200, gpu_total_vram_mb=1000,
        )


# ------------------------------------------------------------------ guard decisions
async def _check(
    tmp_path: Path,
    snapshot: ResourceSnapshot | None,
    tier: RouteTier = RouteTier.LOCAL_SMALL,
    *,
    failing: bool = False,
    **settings_overrides: Any,
) -> ResourceDecision:
    sampler = FailingSampler() if failing else FakeSampler([snapshot])  # type: ignore[list-item]
    guard = ResourceGuard(
        _settings(tmp_path, **settings_overrides),
        sampler=sampler,  # type: ignore[arg-type]
        clock=ManualClock(),
    )
    try:
        return await guard.check(tier)
    finally:
        await guard.aclose()


async def test_guard_requires_cpu_ram_vram_boundaries(tmp_path: Path) -> None:
    # Defaults: min_available_ram=1024, small model RAM=1024, min_free_vram=512,
    # small model VRAM=2048 -> small tier requires 2048 MB RAM and 2560 MB VRAM.
    allowed = await _check(tmp_path, _snapshot(cpu=10, ram=2048, free=2560, total=4096))
    assert allowed.allowed is True
    assert allowed.reason_code == "ok"
    assert allowed.required_ram_mb == 2048 and allowed.required_vram_mb == 2560
    assert allowed.snapshot is not None and allowed.snapshot.gpu_free_vram_mb == 2560

    for snapshot, code in [
        (_snapshot(cpu=85.0, ram=8192, free=5000), "cpu_high"),
        (_snapshot(cpu=10, ram=2047.9, free=5000), "ram_low"),
        (_snapshot(cpu=10, ram=8192, gpu=False, error="no driver"), "vram_unavailable"),
        (_snapshot(cpu=10, ram=8192, free=2559.9, total=4096), "vram_low"),
    ]:
        decision = await _check(tmp_path, snapshot)
        assert decision.allowed is False
        assert decision.reason_code == code
        assert decision.snapshot is not None

    strong_low = await _check(tmp_path, _snapshot(cpu=10, ram=4096, free=3583, total=4096), RouteTier.LOCAL_STRONG)
    assert strong_low.allowed is False and strong_low.reason_code == "vram_low"
    assert strong_low.required_ram_mb == 3072 and strong_low.required_vram_mb == 3584
    strong_ok = await _check(tmp_path, _snapshot(cpu=10, ram=3072, free=3584, total=4096), RouteTier.LOCAL_STRONG)
    assert strong_ok.allowed is True


async def test_guard_cpu_only_mode_cloud_tier_and_sampling_failure(tmp_path: Path) -> None:
    # model_vram_mb=0 => CPU-only local execution does not require a GPU reading.
    cpu_only = await _check(
        tmp_path,
        _snapshot(cpu=10, ram=2048, gpu=False, error="no driver"),
        ollama_model_small_vram_mb=0,
    )
    assert cpu_only.allowed is True and cpu_only.required_vram_mb == 0.0

    cloud = await _check(tmp_path, None, RouteTier.CLOUD, failing=True)
    assert cloud.allowed is True and cloud.reason_code == "ok"
    assert cloud.required_ram_mb == 0.0 and cloud.snapshot is None

    failed = await _check(tmp_path, None, failing=True)
    assert failed.allowed is False and failed.reason_code == "sample_failed"
    assert "资源采样失败" in failed.reason


async def test_guard_caches_snapshots_until_sample_interval(tmp_path: Path) -> None:
    settings = _settings(tmp_path, resource_sample_interval_seconds=2.0)
    sampler = FakeSampler([_snapshot()])
    clock = ManualClock()
    guard = ResourceGuard(settings, sampler=sampler, clock=clock)
    try:
        await guard.check(RouteTier.LOCAL_SMALL)
        await guard.check(RouteTier.LOCAL_SMALL)
        assert sampler.calls == 1
        clock.advance(1.9)
        await guard.check(RouteTier.LOCAL_SMALL)
        assert sampler.calls == 1
        clock.advance(0.2)
        await guard.check(RouteTier.LOCAL_SMALL)
        assert sampler.calls == 2
        await guard.snapshot(force=True)
        assert sampler.calls == 3
    finally:
        await guard.aclose()
    assert sampler.closed is True


# ------------------------------------------------------------------ real monitor with fakes
class _FakeMemory:
    total = 16 * 1024 ** 3
    available = 8 * 1024 ** 3


class _FakePsutil:
    def __init__(self) -> None:
        self.cpu_calls = 0

    def cpu_percent(self, interval: Any = None) -> float:
        self.cpu_calls += 1
        return 12.5

    def virtual_memory(self) -> _FakeMemory:
        return _FakeMemory()


class _FakeMemInfo:
    total = 4 * 1024 ** 3
    free = 3 * 1024 ** 3


class _FakeNvml:
    def __init__(self) -> None:
        self.init_calls = 0
        self.shutdown_calls = 0
        self.requested_indices: list[int] = []

    def nvmlInit(self) -> None:
        self.init_calls += 1

    def nvmlShutdown(self) -> None:
        self.shutdown_calls += 1

    def nvmlDeviceGetHandleByIndex(self, index: int) -> str:
        self.requested_indices.append(index)
        return f"handle-{index}"

    def nvmlDeviceGetName(self, handle: str) -> bytes:
        return b"Fake GPU"

    def nvmlDeviceGetMemoryInfo(self, handle: str) -> _FakeMemInfo:
        return _FakeMemInfo()


class _FailingNvml(_FakeNvml):
    def nvmlDeviceGetHandleByIndex(self, index: int) -> str:
        raise RuntimeError("no device at index")


async def test_resource_monitor_maps_psutil_and_nvml(tmp_path: Path) -> None:
    settings = _settings(tmp_path, gpu_index=1)
    psutil = _FakePsutil()
    nvml = _FakeNvml()
    monitor = ResourceMonitor(
        settings, psutil_module=psutil, nvml_module=nvml, use_thread=False
    )
    try:
        snapshot = await monitor.sample()
        assert snapshot.cpu_percent == 12.5
        assert snapshot.available_ram_mb == pytest.approx(8192.0)
        assert snapshot.gpu_index == 1
        assert snapshot.gpu_available is True
        assert snapshot.gpu_name == "Fake GPU"
        assert snapshot.gpu_free_vram_mb == pytest.approx(3072.0)
        assert snapshot.gpu_total_vram_mb == pytest.approx(4096.0)
        assert snapshot.gpu_error is None
        await monitor.sample()
        assert nvml.init_calls == 1
        assert nvml.requested_indices == [1, 1]
    finally:
        await monitor.aclose()
    assert nvml.shutdown_calls == 1


async def test_resource_monitor_degrades_when_nvml_fails_or_missing(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    psutil = _FakePsutil()
    failing = _FailingNvml()
    monitor = ResourceMonitor(
        settings, psutil_module=psutil, nvml_module=failing, use_thread=False
    )
    snapshot = await monitor.sample()
    assert snapshot.cpu_percent == 12.5
    assert snapshot.gpu_available is False
    assert snapshot.gpu_free_vram_mb is None
    assert "RuntimeError" in (snapshot.gpu_error or "")

    def missing_loader() -> Any:
        raise RuntimeError("not installed")

    monitor2 = ResourceMonitor(
        settings, psutil_module=psutil, nvml_loader=missing_loader, use_thread=False
    )
    snapshot2 = await monitor2.sample()
    assert snapshot2.gpu_available is False
    assert "pynvml 不可用" in (snapshot2.gpu_error or "")


# ------------------------------------------------------------------ engine integration
class RecordingGateway:
    def __init__(self, outcomes: Sequence[Any], provider_name: str) -> None:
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


class StaticQueen:
    def __init__(self, draft: PlanDraft) -> None:
        self.draft = draft

    async def plan(self, goal: Goal, *, available_tools: Sequence[str] = ()) -> PlanDraft:
        return self.draft

    async def review(
        self, goal: Goal, task: Task, artifact: Artifact, *, upstream_context: str = ""
    ) -> ValidationResult:
        return ValidationResult(approved=True, score=95, feedback="通过")

    async def synthesize(
        self, goal: Goal, tasks: Sequence[Task], artifacts: Sequence[Artifact]
    ) -> str:
        return "# 最终交付物\n\n" + "\n\n".join(artifact.content for artifact in artifacts)


def _plan() -> PlanDraft:
    return PlanDraft(
        summary="单任务计划",
        tasks=[
            TaskSpec(
                key="T1",
                title="资源测试任务",
                description="完成资源测试任务",
                acceptance_criteria=["给出成果"],
                complexity=1,
            )
        ],
    )


def _worker_response(content: str) -> LLMResponse:
    payload = json.dumps(
        {"summary": "摘要", "content": content, "memory_notes": []}, ensure_ascii=False
    )
    return LLMResponse(
        provider="deepseek",
        model="deepseek-flash",
        content=payload,
        finish_reason=FinishReason.STOP,
        usage=TokenUsage(input_tokens=5, output_tokens=3),
    )


async def _make_resource_engine(
    tmp_path: Path,
    *,
    settings: Settings,
    guard: ResourceGuard,
    local: RecordingGateway,
    cloud: RecordingGateway | None,
) -> tuple[Database, NestEngine]:
    db = Database(":memory:")
    await db.initialize()
    router = ModelRouter(
        settings,
        cloud_gateway=cloud,  # type: ignore[arg-type]
        local_gateway=local,  # type: ignore[arg-type]
        local_small_model="small-model",
        local_strong_model=None,
    )
    engine = NestEngine(
        settings=settings,
        db=db,
        queen=StaticQueen(_plan()),  # type: ignore[arg-type]
        worker_executor=WorkerExecutor(settings),
        router=router,  # type: ignore[arg-type]
        resource_guard=guard,
    )
    return db, engine


async def test_engine_falls_back_to_cloud_when_local_resources_denied(tmp_path: Path) -> None:
    settings = _settings(tmp_path, allow_cloud_workers=True, routing_mode="local_first")
    local = RecordingGateway([_worker_response("本地结果")], "ollama")
    cloud = RecordingGateway([_worker_response("云端结果")], "deepseek")
    guard = ResourceGuard(
        settings,
        sampler=FakeSampler([_snapshot(cpu=95, ram=8192, free=5000)]),
        clock=ManualClock(),
    )
    db, engine = await _make_resource_engine(
        tmp_path, settings=settings, guard=guard, local=local, cloud=cloud
    )
    try:
        result = await engine.run_goal(
            GoalCreate(prompt="资源回退", title="资源回退", allow_cloud_workers=True)
        )
        assert result.goal.status is GoalStatus.COMPLETED
        assert result.final_path is not None
        assert local.calls == [] and len(cloud.calls) == 1
        assert cloud.calls[0][0].model == settings.cloud_worker_model
    finally:
        await db.close()
        await guard.aclose()


async def test_engine_waits_for_local_resources_then_runs(tmp_path: Path) -> None:
    settings = _settings(
        tmp_path,
        allow_cloud_workers=False,
        routing_mode="local_only",
        resource_sample_interval_seconds=0.2,
        scheduler_tick_seconds=0.05,
    )
    local = RecordingGateway([_worker_response("本地结果")], "ollama")
    guard = ResourceGuard(
        settings,
        sampler=FakeSampler([
            _snapshot(cpu=95, ram=8192, free=5000),
            _snapshot(cpu=10, ram=8192, free=5000),
        ]),
        clock=TickingClock(step_seconds=1.0),
    )
    db, engine = await _make_resource_engine(
        tmp_path, settings=settings, guard=guard, local=local, cloud=None
    )
    try:
        result = await engine.run_goal(
            GoalCreate(prompt="资源等待", title="资源等待", allow_cloud_workers=False)
        )
        assert result.goal.status is GoalStatus.COMPLETED
        assert result.final_path is not None
        assert len(local.calls) == 1
    finally:
        await db.close()
        await guard.aclose()


async def test_guard_does_not_double_count_an_already_loaded_model(tmp_path: Path) -> None:
    settings = _settings(
        tmp_path,
        min_available_ram_mb=256,
        min_free_vram_mb=64,
        ollama_model_small_ram_mb=512,
        ollama_model_small_vram_mb=512,
        ollama_model_small="small-model",
    )
    snapshot = _snapshot(ram=700, free=300, total=4096)

    async def loaded() -> set[str]:
        return {"small-model:latest"}

    guard = ResourceGuard(
        settings,
        sampler=FakeSampler([snapshot]),
        clock=ManualClock(),
        loaded_models=loaded,
    )
    try:
        decision = await guard.check(RouteTier.LOCAL_SMALL)
        assert decision.allowed is True
        assert decision.required_ram_mb == 256
        assert decision.required_vram_mb == 64
    finally:
        await guard.aclose()

    async def not_loaded() -> set[str]:
        return set()

    cold_guard = ResourceGuard(
        settings,
        sampler=FakeSampler([snapshot]),
        clock=ManualClock(),
        loaded_models=not_loaded,
    )
    try:
        cold = await cold_guard.check(RouteTier.LOCAL_SMALL)
        assert cold.allowed is False
        assert cold.reason_code == "ram_low"
    finally:
        await cold_guard.aclose()
