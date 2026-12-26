"""Tests for the domain exception hierarchy."""

from __future__ import annotations

from ant_nest.errors import (
    AuthenticationError,
    InsufficientBalanceError,
    PermanentProviderError,
    ProviderError,
    RateLimitError,
    TransientProviderError,
)


def test_provider_error_retry_classification() -> None:
    transient = TransientProviderError(
        "temporary", provider="deepseek", model="deepseek-v4-pro", status_code=503
    )
    permanent = PermanentProviderError(
        "bad request", provider="deepseek", model="deepseek-v4-pro", status_code=400
    )
    rate_limited = RateLimitError("slow down", retry_after_seconds=2.5, status_code=429)

    assert transient.retryable is True
    assert transient.code == "provider_transient_error"
    assert transient.provider == "deepseek"
    assert transient.status_code == 503
    assert isinstance(transient, ProviderError)

    assert permanent.retryable is False
    assert permanent.code == "provider_permanent_error"

    assert isinstance(rate_limited, TransientProviderError)
    assert rate_limited.retry_after_seconds == 2.5

    assert isinstance(AuthenticationError("bad key"), PermanentProviderError)
    assert isinstance(InsufficientBalanceError("empty"), PermanentProviderError)


def test_error_repr_and_details() -> None:
    error = ProviderError("gateway down", details={"endpoint": "/chat/completions"})
    assert error.details == {"endpoint": "/chat/completions"}
    assert "provider_error" in repr(error)
    assert str(error) == "gateway down"
