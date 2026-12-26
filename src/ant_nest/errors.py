"""Domain exception hierarchy for ANT NEST.

Every error carries a stable ``code`` and optional structured ``details`` so
that logs, CLI messages and retry decisions never depend on parsing message
text. ``retryable`` classifies provider errors for the gateway's bounded retry
policy.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


class AntNestError(Exception):
    """Base class for all ANT NEST domain errors."""

    code: str = "ant_nest_error"
    retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = dict(details or {})

    def __repr__(self) -> str:
        return f"{type(self).__name__}(code={self.code!r}, message={self.message!r})"


class ConfigError(AntNestError):
    """Configuration, environment or filesystem setup is invalid."""

    code = "config_error"


class ProviderError(AntNestError):
    """Base class for model-provider call failures."""

    code = "provider_error"
    retryable = False

    def __init__(
        self,
        message: str,
        *,
        provider: str = "",
        model: str = "",
        status_code: int | None = None,
        retry_after_seconds: float | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message, details=details)
        self.provider = provider
        self.model = model
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds


class TransientProviderError(ProviderError):
    """Temporary failure: network error, timeout, HTTP 408/429/5xx."""

    code = "provider_transient_error"
    retryable = True


class RateLimitError(TransientProviderError):
    """Provider rejected the call due to rate limiting (HTTP 429)."""

    code = "provider_rate_limited"


class PermanentProviderError(ProviderError):
    """Failure that must not be retried unchanged."""

    code = "provider_permanent_error"


class AuthenticationError(PermanentProviderError):
    """API key is missing, invalid or unauthorized (HTTP 401/403)."""

    code = "provider_auth_error"


class InsufficientBalanceError(PermanentProviderError):
    """DeepSeek account balance is insufficient (HTTP 402)."""

    code = "provider_insufficient_balance"


class BudgetExceededError(AntNestError):
    """A goal's USD or token budget does not allow the next model call."""

    code = "budget_exceeded"


class ResourceDeniedError(AntNestError):
    """Local CPU/RAM/GPU resources do not allow admitting another worker."""

    code = "resource_denied"


class PlanValidationError(AntNestError):
    """A plan produced by the Queen violates the task-plan contract."""

    code = "plan_invalid"


class OutputParseError(AntNestError):
    """A model response could not be parsed into the required structure."""

    code = "output_parse_error"


class TaskTimeoutError(AntNestError):
    """A worker attempt exceeded its configured task timeout."""

    code = "task_timeout"


class ModelQueueTimeoutError(AntNestError):
    """A model request waited too long for its per-model queue slot."""

    code = "model_queue_timeout"


class LeaseError(AntNestError):
    """Engine or run lease is missing, expired or owned by another instance."""

    code = "lease_error"


class PluginError(AntNestError):
    """Plugin discovery, loading or registration failed."""

    code = "plugin_error"


class PolicyDeniedError(AntNestError):
    """A worker attempted an action that the tool policy does not allow."""

    code = "policy_denied"


class RecoveryError(AntNestError):
    """Startup recovery could not bring persisted state to a safe state."""

    code = "recovery_error"


class StorageError(AntNestError):
    """Base class for SQLite persistence errors."""

    code = "storage_error"


class NotFoundError(StorageError):
    """A requested row does not exist."""

    code = "storage_not_found"


class ConflictError(StorageError):
    """A write conflicts with an existing row or a uniqueness/state rule."""

    code = "storage_conflict"
