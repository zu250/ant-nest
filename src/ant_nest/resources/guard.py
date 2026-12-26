"""Resource admission guard for local worker routes."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import datetime

from pydantic import Field

from ant_nest.config import Settings
from ant_nest.resources.monitor import ResourceMonitor, ResourceSampler, ResourceSnapshot
from ant_nest.schemas import RouteTier
from ant_nest.schemas.common import AntModel, utc_now


def _normalize_model_name(name: str) -> str:
    value = name.strip().casefold()
    return value[: -len(":latest")] if value.endswith(":latest") else value


class ResourceDecision(AntModel):
    """Result of an admission check, including the snapshot used."""

    allowed: bool
    reason_code: str = Field(min_length=1, max_length=64)
    reason: str = Field(default="", max_length=500)
    tier: RouteTier
    required_ram_mb: float = Field(default=0.0, ge=0.0)
    required_vram_mb: float = Field(default=0.0, ge=0.0)
    snapshot: ResourceSnapshot | None = None


class ResourceGuard:
    """Caches resource snapshots and decides whether a local tier is admissible.

    Requirements for a local tier are: CPU usage below ``cpu_high_percent``,
    available RAM at least ``min_available_ram_mb + model_ram_mb``, and (when
    the configured model VRAM footprint is positive) GPU availability with free
    VRAM at least ``min_free_vram_mb + model_vram_mb``. Setting a model's VRAM
    footprint to 0 allows CPU-only local execution. Cloud routes are never
    gated.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        sampler: ResourceSampler | None = None,
        clock: Callable[[], datetime] | None = None,
        loaded_models: Callable[[], Awaitable[set[str]]] | None = None,
    ) -> None:
        self._settings = settings
        self._sampler: ResourceSampler = sampler if sampler is not None else ResourceMonitor(settings)
        self._clock = clock or utc_now
        self._cached: ResourceSnapshot | None = None
        self._last_sampled_at: datetime | None = None
        self._loaded_models = loaded_models
        self._loaded_names: set[str] | None = None
        self._loaded_at: datetime | None = None

    async def _loaded_model_names(self) -> set[str]:
        if self._loaded_models is None:
            return set()
        now = self._clock()
        if (
            self._loaded_names is not None
            and self._loaded_at is not None
            and (now - self._loaded_at).total_seconds()
            < self._settings.resource_sample_interval_seconds
        ):
            return self._loaded_names
        try:
            names = await self._loaded_models()
            loaded = {_normalize_model_name(name) for name in names if name.strip()}
        except Exception:  # noqa: BLE001 - fail safe: require full memory when unknown
            loaded = set()
        self._loaded_names = loaded
        self._loaded_at = now
        return loaded

    async def snapshot(self, *, force: bool = False) -> ResourceSnapshot:
        now = self._clock()
        due = True
        if not force and self._cached is not None and self._last_sampled_at is not None:
            age = (now - self._last_sampled_at).total_seconds()
            due = age < 0 or age >= self._settings.resource_sample_interval_seconds
        if due:
            self._cached = await self._sampler.sample()
            self._last_sampled_at = now
        return self._cached

    async def check(self, tier: RouteTier) -> ResourceDecision:
        if tier is RouteTier.CLOUD:
            return ResourceDecision(
                allowed=True,
                reason_code="ok",
                reason="云端路线不占用本地资源",
                tier=tier,
            )
        try:
            snapshot = await self.snapshot()
        except Exception as exc:  # noqa: BLE001 - fail closed for local workers
            return ResourceDecision(
                allowed=False,
                reason_code="sample_failed",
                reason=f"资源采样失败：{type(exc).__name__}: {exc}"[:500],
                tier=tier,
            )

        if tier is RouteTier.LOCAL_SMALL:
            model_ram_mb = self._settings.ollama_model_small_ram_mb
            model_vram_mb = self._settings.ollama_model_small_vram_mb
            configured_model = self._settings.ollama_model_small
        else:
            model_ram_mb = self._settings.ollama_model_strong_ram_mb
            model_vram_mb = self._settings.ollama_model_strong_vram_mb
            configured_model = self._settings.ollama_model_strong
        already_loaded = bool(
            configured_model
            and _normalize_model_name(configured_model) in await self._loaded_model_names()
        )
        required_ram_mb = float(self._settings.min_available_ram_mb) + (
            0.0 if already_loaded else float(model_ram_mb)
        )
        if model_vram_mb <= 0:
            required_vram_mb = 0.0
        else:
            required_vram_mb = float(self._settings.min_free_vram_mb) + (
                0.0 if already_loaded else float(model_vram_mb)
            )
        base = {
            "tier": tier,
            "required_ram_mb": required_ram_mb,
            "required_vram_mb": required_vram_mb,
            "snapshot": snapshot,
        }
        if snapshot.cpu_percent >= self._settings.cpu_high_percent:
            return ResourceDecision(
                allowed=False,
                reason_code="cpu_high",
                reason=(
                    f"CPU 使用率 {snapshot.cpu_percent:.1f}% ≥ 阈值 "
                    f"{self._settings.cpu_high_percent}%"
                )[:500],
                **base,
            )
        if snapshot.available_ram_mb < required_ram_mb:
            return ResourceDecision(
                allowed=False,
                reason_code="ram_low",
                reason=(
                    f"可用内存 {snapshot.available_ram_mb:.0f} MB < 所需 "
                    f"{required_ram_mb:.0f} MB（含系统预留）"
                )[:500],
                **base,
            )
        if model_vram_mb > 0:
            if not snapshot.gpu_available or snapshot.gpu_free_vram_mb is None:
                return ResourceDecision(
                    allowed=False,
                    reason_code="vram_unavailable",
                    reason=f"无法读取 GPU 显存：{snapshot.gpu_error or 'GPU 不可用'}"[:500],
                    **base,
                )
            if snapshot.gpu_free_vram_mb < required_vram_mb:
                return ResourceDecision(
                    allowed=False,
                    reason_code="vram_low",
                    reason=(
                        f"空闲显存 {snapshot.gpu_free_vram_mb:.0f} MB < 所需 "
                        f"{required_vram_mb:.0f} MB（含显存预留）"
                    )[:500],
                    **base,
                )
        return ResourceDecision(
            allowed=True,
            reason_code="ok",
            reason="资源满足本地工蚁准入",
            **base,
        )

    async def aclose(self) -> None:
        aclose = getattr(self._sampler, "aclose", None)
        if aclose is not None:
            await aclose()


__all__ = ["ResourceDecision", "ResourceGuard"]
