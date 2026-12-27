"""Model routing for worker execution.

Chooses between an available local Ollama tier (small/strong) and the cloud
worker route according to routing mode, task complexity, goal cloud permission
and current concurrency occupancy. No network calls are made here; callers
pass the models that are actually configured and installed.
"""

from __future__ import annotations

from dataclasses import dataclass

from ant_nest.config import Settings
from ant_nest.providers.gateway import LLMGateway
from ant_nest.schemas import RouteTier


@dataclass(frozen=True, slots=True)
class ModelRoute:
    """Concrete worker route: tier, provider, model, token cap and gateway."""

    tier: RouteTier
    provider: str
    model: str
    max_tokens: int
    gateway: LLMGateway
    is_local: bool


class ModelRouter:
    """Deterministic, side-effect-free route selection."""

    def __init__(
        self,
        settings: Settings,
        *,
        cloud_gateway: LLMGateway | None,
        local_gateway: LLMGateway | None,
        local_small_model: str | None = None,
        local_strong_model: str | None = None,
    ) -> None:
        self._settings = settings
        self._cloud_gateway = cloud_gateway
        self._local_gateway = local_gateway
        self._local_models: dict[RouteTier, str | None] = {
            RouteTier.LOCAL_SMALL: local_small_model or None,
            RouteTier.LOCAL_STRONG: local_strong_model or None,
        }

    @property
    def has_local_worker(self) -> bool:
        return self._local_gateway is not None and any(self._local_models.values())

    @property
    def has_cloud_worker(self) -> bool:
        return self._cloud_gateway is not None

    def can_route(self, *, allow_cloud: bool) -> bool:
        """Whether at least one worker route could ever be used."""
        settings = self._settings
        cloud_ok = (
            allow_cloud
            and self._cloud_gateway is not None
            and settings.max_cloud_workers > 0
        )
        local_ok = self.has_local_worker and settings.max_local_workers > 0
        if settings.routing_mode == "cloud_only_workers":
            return cloud_ok
        if settings.routing_mode == "local_only":
            return local_ok
        return local_ok or cloud_ok

    def _local_route(self, tier: RouteTier) -> ModelRoute | None:
        gateway = self._local_gateway
        model = self._local_models.get(tier)
        if gateway is None or not model:
            return None
        return ModelRoute(
            tier=tier,
            provider=gateway.provider_name,
            model=model,
            max_tokens=self._settings.ollama_max_output_tokens,
            gateway=gateway,
            is_local=True,
        )

    def _cloud_route(self) -> ModelRoute | None:
        gateway = self._cloud_gateway
        if gateway is None:
            return None
        return ModelRoute(
            tier=RouteTier.CLOUD,
            provider=gateway.provider_name,
            model=self._settings.cloud_worker_model,
            max_tokens=self._settings.cloud_worker_max_tokens,
            gateway=gateway,
            is_local=False,
        )

    def select(
        self,
        *,
        complexity: int,
        allow_cloud: bool,
        local_busy: int,
        cloud_busy: int,
        prefer_local_wait: bool = False,
    ) -> ModelRoute | None:
        """Pick a route for one task or return ``None`` when it must wait."""
        settings = self._settings
        cloud_available = allow_cloud and self._cloud_gateway is not None
        cloud_slot = (
            cloud_available and cloud_busy < settings.max_cloud_workers
        )
        local_slot = (
            self._local_gateway is not None
            and local_busy < settings.max_local_workers
        )

        local_route: ModelRoute | None = None
        if local_slot:
            order = (
                (RouteTier.LOCAL_SMALL, RouteTier.LOCAL_STRONG)
                if complexity <= 2
                else (RouteTier.LOCAL_STRONG, RouteTier.LOCAL_SMALL)
            )
            for tier in order:
                local_route = self._local_route(tier)
                if local_route is not None:
                    break
        cloud_route = self._cloud_route() if cloud_slot else None

        if settings.routing_mode == "cloud_only_workers":
            return cloud_route
        if settings.routing_mode == "local_only":
            return local_route
        if (
            settings.routing_mode == "hybrid_complex_cloud"
            and complexity >= settings.cloud_complexity_threshold
        ):
            return cloud_route if cloud_route is not None else local_route
        # local_first: local preferred; cloud is the fallback when no local
        # model is usable or all local slots are occupied.
        if local_route is not None:
            return local_route
        if (
            prefer_local_wait
            and self.has_local_worker
            and settings.max_local_workers > 0
        ):
            # BALANCED/DEEP prefer waiting for a local slot over spending a
            # scarce cloud API call just because the local worker is busy.
            return None
        return cloud_route


__all__ = ["ModelRoute", "ModelRouter"]
