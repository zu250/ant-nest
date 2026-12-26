"""Tests for resource-, demand- and latency-aware local concurrency."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ant_nest.config import Settings
from ant_nest.core.adaptive import AdaptiveConcurrency
from ant_nest.resources.guard import ResourceDecision
from ant_nest.resources.monitor import ResourceSnapshot
from ant_nest.schemas import RouteTier


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        max_local_workers=2,
        ollama_model_small_ram_mb=256,
        ollama_model_small_vram_mb=256,
        local_slowdown_ratio=1.5,
        gpu_high_percent=85.0,
    )


def _snapshot(**overrides: Any) -> ResourceSnapshot:
    values: dict[str, Any] = {
        "cpu_percent": 10.0,
        "available_ram_mb": 4096.0,
        "gpu_available": True,
        "gpu_free_vram_mb": 4096.0,
        "gpu_total_vram_mb": 4096.0,
        "gpu_utilization_percent": 10.0,
    }
    values.update(overrides)
    return ResourceSnapshot(**values)


def _decision(snapshot: ResourceSnapshot, *, allowed: bool = True, reason: str = "ok") -> ResourceDecision:
    return ResourceDecision(
        allowed=allowed,
        reason_code="ok" if allowed else "vram_low",
        reason=reason,
        tier=RouteTier.LOCAL_SMALL,
        required_ram_mb=512.0,
        required_vram_mb=512.0,
        snapshot=snapshot,
    )


class _Guard:
    def __init__(self, decision: ResourceDecision) -> None:
        self.decision = decision

    async def check(self, tier: RouteTier) -> ResourceDecision:
        return self.decision


async def test_adaptive_capacity_warms_up_and_responds_to_demand(tmp_path: Path) -> None:
    snapshot = _snapshot()
    guard = _Guard(_decision(snapshot))
    controller = AdaptiveConcurrency(_settings(tmp_path), guard)  # type: ignore[arg-type]

    cold = await controller.local_capacity(
        tier=RouteTier.LOCAL_SMALL, model="qwen2.5:3b", local_busy=0, waiting_tasks=2
    )
    assert cold.allowed is True and cold.limit == 1
    assert cold.reason_code == "adaptive_warmup"

    controller.record_local_completion("qwen2.5:3b", 1000)
    warm = await controller.local_capacity(
        tier=RouteTier.LOCAL_SMALL, model="qwen2.5:3b", local_busy=1, waiting_tasks=1
    )
    assert warm.allowed is True and warm.limit == 2


async def test_adaptive_capacity_retreats_on_slowdown_and_gpu_pressure(tmp_path: Path) -> None:
    guard = _Guard(_decision(_snapshot()))
    controller = AdaptiveConcurrency(_settings(tmp_path), guard)  # type: ignore[arg-type]
    controller.record_local_completion("qwen2.5:3b", 1000)
    controller.record_local_completion("qwen2.5:3b", 5000)

    slow = await controller.local_capacity(
        tier=RouteTier.LOCAL_SMALL, model="qwen2.5:3b", local_busy=1, waiting_tasks=2
    )
    assert slow.limit == 1
    assert slow.reason_code == "adaptive_local_slow"

    hot_guard = _Guard(_decision(_snapshot(gpu_utilization_percent=90.0)))
    hot = AdaptiveConcurrency(_settings(tmp_path), hot_guard)  # type: ignore[arg-type]
    hot.record_local_completion("qwen2.5:3b", 1000)
    busy_gpu = await hot.local_capacity(
        tier=RouteTier.LOCAL_SMALL, model="qwen2.5:3b", local_busy=1, waiting_tasks=2
    )
    assert busy_gpu.limit == 1
    assert busy_gpu.reason_code == "adaptive_gpu_busy"


async def test_adaptive_capacity_respects_guard_denial_and_headroom(tmp_path: Path) -> None:
    denied = _Guard(_decision(_snapshot(), allowed=False, reason="显存不足"))
    controller = AdaptiveConcurrency(_settings(tmp_path), denied)  # type: ignore[arg-type]
    result = await controller.local_capacity(
        tier=RouteTier.LOCAL_SMALL, model="qwen2.5:3b", local_busy=0, waiting_tasks=2
    )
    assert result.allowed is False and result.limit == 0
    assert result.reason_code == "vram_low"

    tight_guard = _Guard(_decision(_snapshot(available_ram_mb=600.0)))
    tight = AdaptiveConcurrency(_settings(tmp_path), tight_guard)  # type: ignore[arg-type]
    tight.record_local_completion("qwen2.5:3b", 1000)
    limited = await tight.local_capacity(
        tier=RouteTier.LOCAL_SMALL, model="qwen2.5:3b", local_busy=0, waiting_tasks=2
    )
    assert limited.allowed is True and limited.limit == 1
