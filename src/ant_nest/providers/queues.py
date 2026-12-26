"""Per-model request queues shared by all gateways in one engine runtime.

Cloud (DeepSeek), local (Ollama) and other providers get independent default
limits, and every ``(provider, model)`` pair owns its own semaphore. The queue
is independent from worker slots: planning, validation and synthesis calls all
pass through it too.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from ant_nest.config import Settings
from ant_nest.errors import ModelQueueTimeoutError


class ModelRequestGate:
    """Lazy per-model concurrency gates with waiting/active observability."""

    def __init__(
        self,
        *,
        cloud_limit: int = 4,
        local_limit: int = 1,
        other_limit: int = 2,
        wait_timeout_seconds: float | None = None,
    ) -> None:
        for label, value in (
            ("cloud_limit", cloud_limit),
            ("local_limit", local_limit),
            ("other_limit", other_limit),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{label} 必须是正整数")
        self._limits = {
            "cloud": cloud_limit,
            "local": local_limit,
            "other": other_limit,
        }
        if wait_timeout_seconds is not None and wait_timeout_seconds <= 0:
            raise ValueError("wait_timeout_seconds 必须大于 0")
        self._wait_timeout_seconds = wait_timeout_seconds
        self._semaphores: dict[tuple[str, str], asyncio.Semaphore] = {}
        self._waiting: dict[tuple[str, str], int] = defaultdict(int)
        self._active: dict[tuple[str, str], int] = defaultdict(int)

    @classmethod
    def from_settings(cls, settings: Settings) -> "ModelRequestGate":
        return cls(
            cloud_limit=settings.model_queue_cloud_limit,
            local_limit=settings.model_queue_local_limit,
            other_limit=settings.model_queue_other_limit,
            wait_timeout_seconds=settings.model_queue_wait_timeout_seconds,
        )

    @staticmethod
    def _category(provider: str) -> str:
        normalized = provider.strip().lower()
        if normalized == "deepseek":
            return "cloud"
        if normalized == "ollama":
            return "local"
        return "other"

    def limit_for(self, provider: str, model: str = "") -> int:
        """Return the independent limit for this provider/model pair."""
        return self._limits[self._category(provider)]

    def _semaphore(self, key: tuple[str, str]) -> asyncio.Semaphore:
        semaphore = self._semaphores.get(key)
        if semaphore is None:
            semaphore = asyncio.Semaphore(self.limit_for(key[0], key[1]))
            self._semaphores[key] = semaphore
        return semaphore

    @asynccontextmanager
    async def permit(self, *, provider: str, model: str) -> AsyncIterator[None]:
        key = (provider, model)
        semaphore = self._semaphore(key)
        self._waiting[key] += 1
        try:
            if self._wait_timeout_seconds is None:
                await semaphore.acquire()
            else:
                await asyncio.wait_for(
                    semaphore.acquire(), timeout=self._wait_timeout_seconds
                )
        except TimeoutError as exc:
            self._waiting[key] -= 1
            raise ModelQueueTimeoutError(
                f"模型请求队列等待超过 {self._wait_timeout_seconds:g} 秒：{provider}/{model}",
                details={"provider": provider, "model": model},
            ) from exc
        except BaseException:
            self._waiting[key] -= 1
            raise
        self._waiting[key] -= 1
        self._active[key] += 1
        try:
            yield
        finally:
            self._active[key] -= 1
            semaphore.release()

    def waiting(self, provider: str, model: str) -> int:
        return self._waiting.get((provider, model), 0)

    def active(self, provider: str, model: str) -> int:
        return self._active.get((provider, model), 0)

    def total_waiting(self) -> int:
        return sum(self._waiting.values())

    def snapshot(self) -> dict[str, dict[str, object]]:
        keys = set(self._semaphores) | set(self._waiting) | set(self._active)
        return {
            f"{provider}/{model}": {
                "category": self._category(provider),
                "limit": self.limit_for(provider, model),
                "active": self._active.get((provider, model), 0),
                "waiting": self._waiting.get((provider, model), 0),
            }
            for provider, model in sorted(keys)
        }


__all__ = ["ModelRequestGate"]
