"""Shared pytest fixtures for ANT NEST tests."""

from __future__ import annotations

import os

import pytest

from ant_nest.logging_setup import shutdown_logging


@pytest.fixture(autouse=True)
def _isolate_ant_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove host ANT_*/DEEPSEEK_* variables and close log handlers after each test."""
    for key in list(os.environ):
        if key.startswith(("ANT_", "DEEPSEEK_")):
            monkeypatch.delenv(key, raising=False)
    yield
    shutdown_logging()
