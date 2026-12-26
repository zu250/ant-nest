"""Resource-, demand- and latency-aware local worker concurrency."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

from ant_nest.config import Settings
from ant_nest.resources.guard import ResourceGuard
from ant_nest.resources.monitor import ResourceSnapshot
from ant_nest.schemas import RouteTier


@dataclass(frozen=True, slots=True)
class CapacityDecision:
    allowed: bool
    limit: int
    reason_code: str
    reason: str
    snapshot: ResourceSnapshot | None = None


class AdaptiveConcurrency:
    """Choose an effective local concurrency between 0 and the configured cap.

    The guard remains the safety authority for CPU/RAM/VRAM admission. On top
    of that, this controller:
    - reduces to one slot under high GPU utilization;
    - keeps extra slots only within the measured memory headroom;
    - waits for at least one local timing sample before opening a second slot;
    - cuts back to one when the newest sample is much slower than the baseline;
    - only opens capacity for tasks actually waiting in the READY queue.
    """

    def __init__(self, settings: Settings, guard: ResourceGuard, *, window: int = 5) -> None:
        self._settings = settings
        self._guard = guard
        self._samples: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=window))

    def record_local_completion(self, model: str, duration_ms: float) -> None:
        if duration_ms > 0:
            self._samples[model].append(float(duration_ms))

    def is_slow(self, model: str) -> bool:
        samples = list(self._samples.get(model, ()))
        if len(samples) < 2:
            return False
        baseline = min(samples[:-1])
        if baseline <= 0:
            return False
        return samples[-1] > baseline * self._settings.local_slowdown_ratio

    def _model_memory_mb(self, tier: RouteTier) -> tuple[float, float]:
        settings = self._settings
        if tier is RouteTier.LOCAL_SMALL:
            return float(settings.ollama_model_small_ram_mb), float(
                settings.ollama_model_small_vram_mb
            )
        return float(settings.ollama_model_strong_ram_mb), float(
            settings.ollama_model_strong_vram_mb
        )

    async def local_capacity(
        self,
        *,
        tier: RouteTier,
        model: str,
        local_busy: int,
        waiting_tasks: int,
    ) -> CapacityDecision:
        settings = self._settings
        if settings.max_local_workers <= 0:
            return CapacityDecision(False, 0, "local_disabled", "本地工蚁已禁用")

        guard_decision = await self._guard.check(tier)
        snapshot = guard_decision.snapshot
        if not guard_decision.allowed:
            return CapacityDecision(
                False, 0, guard_decision.reason_code, guard_decision.reason, snapshot
            )

        limit = settings.max_local_workers
        reasons: list[str] = []
        if settings.adaptive_concurrency_enabled and limit > 1:
            if snapshot is not None:
                if (
                    snapshot.gpu_utilization_percent is not None
                    and snapshot.gpu_utilization_percent >= settings.gpu_high_percent
                ):
                    limit = 1
                    reasons.append("gpu_busy")
                model_ram_mb, model_vram_mb = self._model_memory_mb(tier)
                if (
                    model_vram_mb > 0
                    and snapshot.gpu_available
                    and snapshot.gpu_free_vram_mb is not None
                ):
                    extra_vram = max(
                        0.0, snapshot.gpu_free_vram_mb - guard_decision.required_vram_mb
                    )
                    vram_slots = 1 + int(extra_vram // max(1.0, model_vram_mb))
                    limit = min(limit, vram_slots)
                if model_ram_mb > 0:
                    extra_ram = max(
                        0.0, snapshot.available_ram_mb - guard_decision.required_ram_mb
                    )
                    ram_slots = 1 + int(extra_ram // max(1.0, model_ram_mb))
                    limit = min(limit, ram_slots)

            if not self._samples.get(model):
                limit = min(limit, 1)
                reasons.append("warmup")
            elif self.is_slow(model):
                limit = min(limit, 1)
                reasons.append("local_slow")

            demand = max(1, local_busy + max(1, waiting_tasks))
            if limit > demand:
                limit = demand
                reasons.append("demand")

        limit = max(1, min(limit, settings.max_local_workers))
        reason_code = f"adaptive_{reasons[0]}" if reasons else "ok"
        reason = f"自适应本地并发={limit}"
        if reasons:
            reason += f"（{','.join(reasons)}）"
        return CapacityDecision(True, limit, reason_code, reason, snapshot)


__all__ = ["AdaptiveConcurrency", "CapacityDecision"]
