"""Local resource sampling for CPU, available RAM and NVIDIA GPU VRAM.

``psutil`` provides CPU/RAM metrics. NVIDIA GPU metrics use ``nvidia-ml-py``
(module ``pynvml``) and are optional: if the library, driver or configured GPU
index is unavailable the snapshot is marked ``gpu_available=False`` with a
``gpu_error`` rather than failing CPU/RAM sampling.
"""

from __future__ import annotations

import asyncio
import importlib
from collections.abc import Callable
from datetime import datetime
from typing import Any, Protocol

from pydantic import Field, model_validator

from ant_nest.config import Settings
from ant_nest.schemas.common import AntModel, Timestamp, utc_now


class ResourceSnapshot(AntModel):
    """One point-in-time local resource reading."""

    timestamp: Timestamp = Field(default_factory=utc_now)
    cpu_percent: float = Field(ge=0.0, le=100.0)
    available_ram_mb: float = Field(ge=0.0)
    gpu_index: int = Field(default=0, ge=0)
    gpu_available: bool = False
    gpu_name: str | None = Field(default=None, max_length=200)
    gpu_utilization_percent: float | None = Field(default=None, ge=0.0, le=100.0)
    gpu_free_vram_mb: float | None = Field(default=None, ge=0.0)
    gpu_total_vram_mb: float | None = Field(default=None, ge=0.0)
    gpu_error: str | None = Field(default=None, max_length=300)

    @model_validator(mode="after")
    def _check_gpu_fields(self) -> "ResourceSnapshot":
        if self.gpu_available:
            if self.gpu_free_vram_mb is None or self.gpu_total_vram_mb is None:
                raise ValueError(
                    "gpu_available=true 时必须提供 gpu_free_vram_mb 与 gpu_total_vram_mb"
                )
            if self.gpu_free_vram_mb > self.gpu_total_vram_mb:
                raise ValueError("gpu_free_vram_mb 不能大于 gpu_total_vram_mb")
        elif self.gpu_free_vram_mb is not None or self.gpu_total_vram_mb is not None:
            raise ValueError("gpu_available=false 时不能提供 GPU 显存数值")
        return self


class ResourceSampler(Protocol):
    """Async source of resource snapshots."""

    async def sample(self) -> ResourceSnapshot:
        ...

    async def aclose(self) -> None:
        ...


class ResourceMonitor:
    """Real sampler backed by psutil and optional pynvml."""

    def __init__(
        self,
        settings: Settings,
        *,
        psutil_module: Any | None = None,
        nvml_module: Any | None = None,
        nvml_loader: Callable[[], Any] | None = None,
        clock: Callable[[], datetime] | None = None,
        use_thread: bool = True,
    ) -> None:
        self._settings = settings
        self._clock = clock or utc_now
        self._use_thread = use_thread
        if psutil_module is None:
            psutil_module = importlib.import_module("psutil")
        self._psutil = psutil_module
        try:
            # Block briefly once so the first non-blocking sample is meaningful.
            self._psutil.cpu_percent(interval=0.05)
        except Exception:  # noqa: BLE001 - sampler errors are handled in sample()
            pass
        self._nvml = nvml_module
        self._nvml_loader = nvml_loader
        self._nvml_resolved = nvml_module is not None or nvml_loader is not None
        self._nvml_initialized = False

    def _get_nvml(self) -> Any | None:
        if self._nvml is not None:
            return self._nvml
        if self._nvml_resolved:
            return None
        self._nvml_resolved = True
        try:
            if self._nvml_loader is not None:
                self._nvml = self._nvml_loader()
            else:
                self._nvml = importlib.import_module("pynvml")
        except Exception:  # missing library/driver loader
            self._nvml = None
        return self._nvml

    def _sample_snapshot(self) -> ResourceSnapshot:
        cpu = float(self._psutil.cpu_percent(interval=None))
        memory = self._psutil.virtual_memory()
        available_ram_mb = max(0.0, float(memory.available) / (1024.0 * 1024.0))

        gpu_available = False
        gpu_name: str | None = None
        free_vram_mb: float | None = None
        total_vram_mb: float | None = None
        gpu_utilization_percent: float | None = None
        gpu_error: str | None = None
        nvml = self._get_nvml()
        if nvml is None:
            gpu_error = "pynvml 不可用（未安装或没有 NVIDIA 驱动）"
        else:
            try:
                if not self._nvml_initialized:
                    nvml.nvmlInit()
                    self._nvml_initialized = True
                handle = nvml.nvmlDeviceGetHandleByIndex(self._settings.gpu_index)
                raw_name = nvml.nvmlDeviceGetName(handle)
                name = (
                    raw_name.decode("utf-8", errors="replace")
                    if isinstance(raw_name, bytes)
                    else str(raw_name)
                )
                info = nvml.nvmlDeviceGetMemoryInfo(handle)
                free = max(0.0, float(info.free) / (1024.0 * 1024.0))
                total = max(0.0, float(info.total) / (1024.0 * 1024.0))
                if free > total:
                    raise ValueError("NVML 报告的显存空闲值大于总量")
                gpu_available = True
                gpu_name = name[:200]
                free_vram_mb = free
                total_vram_mb = total
                get_util = getattr(nvml, "nvmlDeviceGetUtilizationRates", None)
                if callable(get_util):
                    try:
                        rates = get_util(handle)
                        gpu_utilization_percent = min(
                            100.0, max(0.0, float(rates.gpu))
                        )
                    except Exception:  # noqa: BLE001 - utilization is optional
                        gpu_utilization_percent = None
            except Exception as exc:  # noqa: BLE001 - GPU is optional
                gpu_error = f"{type(exc).__name__}: {exc}"[:300]
                gpu_available = False
                gpu_name = None
                free_vram_mb = None
                total_vram_mb = None

        return ResourceSnapshot(
            timestamp=self._clock(),
            cpu_percent=min(100.0, max(0.0, cpu)),
            available_ram_mb=available_ram_mb,
            gpu_index=self._settings.gpu_index,
            gpu_available=gpu_available,
            gpu_name=gpu_name,
            gpu_utilization_percent=gpu_utilization_percent,
            gpu_free_vram_mb=free_vram_mb,
            gpu_total_vram_mb=total_vram_mb,
            gpu_error=gpu_error,
        )

    async def sample(self) -> ResourceSnapshot:
        if self._use_thread:
            return await asyncio.to_thread(self._sample_snapshot)
        return self._sample_snapshot()

    async def aclose(self) -> None:
        if self._nvml_initialized and self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:  # noqa: BLE001
                pass
            self._nvml_initialized = False


__all__ = ["ResourceSnapshot", "ResourceSampler", "ResourceMonitor"]
