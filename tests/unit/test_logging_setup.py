"""Tests for JSON logging, rotation setup (config), deduplication and redaction."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from ant_nest.config import Settings, load_settings
from ant_nest.logging_setup import (
    REDACTED,
    ConsoleFormatter,
    get_logger,
    redact_text,
    setup_logging,
    shutdown_logging,
)


def _make_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **env: object) -> Settings:
    monkeypatch.setenv("ANT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ANT_LOG_TO_CONSOLE", "false")
    monkeypatch.setenv("ANT_LOG_LEVEL", "DEBUG")
    for key, value in env.items():
        monkeypatch.setenv(key, str(value))
    return load_settings(env_file=None)


def test_redact_text_masks_secrets_and_patterns() -> None:
    text = (
        "key=sk-abcdefgh12345678 Authorization: Bearer topsecretvalue "
        "api_key=plainvalue bearer abcdef123456 secret=hidden"
    )
    redacted = redact_text(text, ["plainvalue"])

    assert "sk-abcdefgh12345678" not in redacted
    assert "topsecretvalue" not in redacted
    assert "plainvalue" not in redacted
    assert "abcdef123456" not in redacted
    assert "hidden" not in redacted
    assert REDACTED in redacted


def test_json_file_logging_with_correlation_and_redaction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    secret = "sk-verysecretvalue-1234567890"
    other_key = "sk-anotherkey123456789"
    settings = _make_settings(monkeypatch, tmp_path, DEEPSEEK_API_KEY=secret)

    setup_logging(settings)
    assert logging.getLogger().level == logging.DEBUG
    logger = get_logger("test.logging")

    logger.info(
        "run.claimed",
        extra={
            "event": "run.claimed",
            "goal_id": "g_1",
            "task_id": "tsk_1",
            "run_id": "run_1",
            "worker_id": "wrk_1",
            "attempt": 1,
            "duration_ms": 12,
        },
    )
    logger.warning(
        f"trace key={secret} Authorization: Bearer abcdef123456 api_key={other_key}"
    )
    try:
        raise ValueError(f"boom {secret}")
    except ValueError:
        logger.exception("worker.failed", extra={"event": "worker.failed", "task_id": "tsk_1"})

    shutdown_logging()

    raw = settings.log_file.read_text(encoding="utf-8")
    lines = raw.splitlines()
    assert len(lines) == 3
    payloads = [json.loads(line) for line in lines]

    first = payloads[0]
    assert first["level"] == "INFO"
    assert first["logger"] == "ant_nest.test.logging"
    assert first["message"] == "run.claimed"
    assert first["event"] == "run.claimed"
    assert first["goal_id"] == "g_1"
    assert first["task_id"] == "tsk_1"
    assert first["run_id"] == "run_1"
    assert first["worker_id"] == "wrk_1"
    assert first["attempt"] == 1
    assert first["extra"]["duration_ms"] == 12
    assert first["timestamp"].endswith("Z")

    second = payloads[1]
    assert secret not in second["message"]
    assert "abcdef123456" not in second["message"]
    assert other_key not in second["message"]
    assert second["message"].count(REDACTED) == 3

    third = payloads[2]
    assert third["event"] == "worker.failed"
    assert "ValueError: boom [REDACTED]" in third["exception"]

    assert secret not in raw
    assert other_key not in raw
    assert "abcdef123456" not in raw


def test_setup_logging_is_idempotent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _make_settings(monkeypatch, tmp_path)

    setup_logging(settings)
    setup_logging(settings)
    logger = get_logger("idempotent")
    logger.info("only.once", extra={"event": "only.once"})
    shutdown_logging()

    lines = settings.log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["event"] == "only.once"


def test_console_formatter_redacts_and_shows_context() -> None:
    record = logging.LogRecord(
        "ant_nest.test",
        logging.INFO,
        __file__,
        1,
        "token is %s",
        ("sk-console-secret-123456",),
        None,
    )
    record.event = "demo.event"
    record.task_id = "tsk_9"

    line = ConsoleFormatter([]).format(record)

    assert "sk-console-secret-123456" not in line
    assert REDACTED in line
    assert "event=demo.event" in line
    assert "task_id=tsk_9" in line
    assert "INFO" in line


def test_get_logger_uses_ant_nest_namespace() -> None:
    assert get_logger().name == "ant_nest"
    assert get_logger("queen").name == "ant_nest.queen"
    assert get_logger("ant_nest.queen").name == "ant_nest.queen"
