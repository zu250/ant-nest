"""Structured logging for ANT NEST.

Console output is concise; the log file uses JSON Lines with rotating files.
Both outputs pass through secret redaction. The configured DeepSeek API key,
Bearer/Authorization headers and common ``api_key=...`` patterns are masked
before anything is written.

Callers should include correlation fields via ``extra``::

    logger.info("run.claimed", extra={
        "event": "run.claimed", "goal_id": goal_id, "task_id": task_id,
        "run_id": run_id, "worker_id": worker_id,
    })
"""

from __future__ import annotations

import json
import logging
import re
import sys
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from typing import Any

from ant_nest.config import Settings
from ant_nest.errors import ConfigError

REDACTED = "[REDACTED]"
_HANDLER_MARKER = "_ant_nest_handler"
_CORRELATION_FIELDS = (
    "event",
    "goal_id",
    "task_id",
    "run_id",
    "worker_id",
    "attempt",
    "provider",
    "model",
)
_RESERVED_RECORD_ATTRS = frozenset(logging.makeLogRecord({}).__dict__) | {
    "message",
    "asctime",
}
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s\"',;]+"),
    re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]{6,}"),
    re.compile(
        r"(?i)((?:api[_-]?key|password|passwd|secret)[\"']?\s*[=:]\s*[\"']?)[^\s,;\"']+"
    ),
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"),
)


def redact_text(text: str, secrets: Iterable[str] = ()) -> str:
    """Mask known secret values and common secret-looking patterns in text."""
    for secret in secrets:
        if secret:
            text = text.replace(secret, REDACTED)
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(
            lambda match: (
                f"{match.group(1) if match.lastindex else ''}{REDACTED}"
            ),
            text,
        )
    return text


def _sanitize(value: Any, secrets: tuple[str, ...]) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return redact_text(value, secrets)
    if isinstance(value, Mapping):
        return {str(key): _sanitize(item, secrets) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_sanitize(item, secrets) for item in value]
    return redact_text(str(value), secrets)


def _utc_iso(created: float) -> str:
    return (
        datetime.fromtimestamp(created, tz=timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


class JsonFormatter(logging.Formatter):
    """Format a log record as one JSON object per line."""

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self._secrets = tuple(secret for secret in secrets if secret)

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": _utc_iso(record.created),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_text(record.getMessage(), self._secrets),
        }
        for field in _CORRELATION_FIELDS:
            value = getattr(record, field, None)
            if value is not None:
                payload[field] = _sanitize(value, self._secrets)

        extra = {
            key: _sanitize(value, self._secrets)
            for key, value in record.__dict__.items()
            if key not in _RESERVED_RECORD_ATTRS
            and key not in _CORRELATION_FIELDS
            and not key.startswith("_")
        }
        if extra:
            payload["extra"] = extra
        if record.exc_info:
            payload["exception"] = redact_text(
                self.formatException(record.exc_info), self._secrets
            )
        if record.stack_info:
            payload["stack"] = redact_text(
                self.formatStack(record.stack_info), self._secrets
            )
        return json.dumps(payload, ensure_ascii=False, default=str)


class ConsoleFormatter(logging.Formatter):
    """Human-readable single-line console formatter with UTC timestamps."""

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self._secrets = tuple(secret for secret in secrets if secret)

    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.fromtimestamp(record.created, tz=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        message = redact_text(record.getMessage(), self._secrets)
        context = " ".join(
            f"{field}={getattr(record, field)}"
            for field in _CORRELATION_FIELDS
            if getattr(record, field, None) is not None
        )
        line = f"{timestamp} {record.levelname:<8} {record.name}: {message}"
        if context:
            line += f" [{redact_text(context, self._secrets)}]"
        if record.exc_info:
            line += "\n" + redact_text(
                self.formatException(record.exc_info), self._secrets
            )
        if record.stack_info:
            line += "\n" + redact_text(
                self.formatStack(record.stack_info), self._secrets
            )
        return line


def _remove_managed_handlers(root: logging.Logger) -> None:
    for handler in list(root.handlers):
        if getattr(handler, _HANDLER_MARKER, False):
            root.removeHandler(handler)
            handler.close()


def setup_logging(settings: Settings) -> logging.Logger:
    """(Re)configure root logging for an engine/CLI process.

    Safe to call repeatedly: previously installed ANT NEST handlers are closed
    and replaced, so records are never duplicated across runs or tests.
    """
    secrets: list[str] = []
    if settings.deepseek_api_key is not None:
        raw_key = settings.deepseek_api_key.get_secret_value()
        if raw_key:
            secrets.append(raw_key)

    settings.ensure_runtime_dirs()
    root = logging.getLogger()
    _remove_managed_handlers(root)
    root.setLevel(settings.log_level)

    if settings.log_to_console:
        console_handler = logging.StreamHandler(stream=sys.stderr)
        console_handler.setFormatter(ConsoleFormatter(secrets))
        setattr(console_handler, _HANDLER_MARKER, True)
        root.addHandler(console_handler)

    try:
        file_handler = RotatingFileHandler(
            settings.log_file,
            maxBytes=settings.log_max_bytes,
            backupCount=settings.log_backup_count,
            encoding="utf-8",
        )
    except OSError as exc:
        _remove_managed_handlers(root)
        raise ConfigError(f"无法打开日志文件 {settings.log_file}: {exc}") from exc
    file_handler.setFormatter(JsonFormatter(secrets))
    setattr(file_handler, _HANDLER_MARKER, True)
    root.addHandler(file_handler)

    # Keep third-party HTTP client logs out of our operational log by default.
    for noisy_logger in ("httpx", "httpcore"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)

    return logging.getLogger("ant_nest")


def shutdown_logging() -> None:
    """Close and remove handlers installed by :func:`setup_logging`."""
    _remove_managed_handlers(logging.getLogger())


def get_logger(name: str = "") -> logging.Logger:
    """Return a logger under the ``ant_nest`` namespace."""
    if not name:
        return logging.getLogger("ant_nest")
    if name == "ant_nest" or name.startswith("ant_nest."):
        return logging.getLogger(name)
    return logging.getLogger(f"ant_nest.{name}")
