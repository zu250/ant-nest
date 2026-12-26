"""Content-addressed cache for validated worker results.

The cache key is the exact worker prompt (goal, task, upstream content,
verified memory, feedback, tool names), combined with provider, model,
worker-prompt version and route parameters. No fuzzy matching is used.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from ant_nest.config import Settings
from ant_nest.schemas import WorkerOutput, utc_now
from ant_nest.storage import Database

WORKER_PROMPT_VERSION = "worker-summary-cache-2026-12-26.1"

_SENSITIVE = re.compile(
    r"(?i)(?:\bapi[_-]?key\b|\bpassword\b|\bpasswd\b|\bsecret\b|\bbearer\s+\S+"
    r"|\baccess[_-]?token\b|\bprivate[_-]?key\b|密码|口令|私钥|密钥|身份证号|银行卡号"
    r"|\bsk-[A-Za-z0-9_-]{8,})"
)
_VOLATILE = (
    "最新消息", "最新数据", "最新", "实时", "今天", "今日", "刚刚", "本月", "本周",
    "新闻", "天气", "股价", "汇率", "行情", "比分",
    "latest", "real-time", "realtime", "today", "news", "weather",
    "stock price", "exchange rate", "breaking",
)


def _norm(text: str) -> str:
    return " ".join(text.split()).strip()


def cache_safe_messages(messages: Sequence[Mapping[str, str]]) -> bool:
    """Reject clearly sensitive or time-sensitive context from the cache."""
    for message in messages:
        content = str(message.get("content", ""))
        lowered = content.casefold()
        if _SENSITIVE.search(content):
            return False
        if any(term.casefold() in lowered for term in _VOLATILE):
            return False
    return True


def cache_safe_result(result: WorkerOutput) -> bool:
    text = f"{result.summary}\n{result.content}\n" + "\n".join(result.memory_notes)
    if _SENSITIVE.search(text):
        return False
    lowered = text.casefold()
    return not any(term.casefold() in lowered for term in _VOLATILE)


def _sha(payload: Any) -> str:
    serialized = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _normalize_mapping(value: Any) -> Any:
    if isinstance(value, str):
        return _norm(value)
    if isinstance(value, Mapping):
        return {str(key): _normalize_mapping(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_mapping(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class CacheDescriptor:
    cache_key: str
    task_key: str
    context_hash: str
    provider: str
    model: str
    prompt_version: str
    params: dict[str, Any]
    memory_notes: tuple[str, ...] = ()

    @property
    def params_json(self) -> str:
        return json.dumps(self.params, ensure_ascii=False, sort_keys=True)


def build_cache_descriptor(
    *,
    provider: str,
    model: str,
    prompt_version: str,
    params: Mapping[str, Any],
    task_content: Mapping[str, Any],
    messages: Sequence[Mapping[str, str]],
    tool_names: Sequence[str],
    memory_notes: Sequence[str] = (),
) -> CacheDescriptor:
    normalized_messages = [
        {"role": message["role"], "content": message["content"]} for message in messages
    ]
    normalized_params = _normalize_mapping(dict(params))
    task_key = _sha(_normalize_mapping(dict(task_content)))
    context_hash = _sha({
        "messages": normalized_messages,
        "tools": sorted(tool_names),
    })
    cache_key = _sha({
        "prompt_version": prompt_version,
        "provider": provider,
        "model": model,
        "params": normalized_params,
        "task_key": task_key,
        "context_hash": context_hash,
    })
    return CacheDescriptor(
        cache_key=cache_key,
        task_key=task_key,
        context_hash=context_hash,
        provider=provider,
        model=model,
        prompt_version=prompt_version,
        params=normalized_params,
        memory_notes=tuple(memory_notes),
    )


def _memory_compatible(
    stored_notes: Sequence[str],
    current_notes: Sequence[str],
    output: WorkerOutput,
) -> bool:
    """Allow only notes that were already present or were produced by this result."""
    if list(current_notes) == list(stored_notes):
        return True
    stored_set = {str(note).strip() for note in stored_notes}
    current_set = {str(note).strip() for note in current_notes}
    if not stored_set.issubset(current_set):
        return False
    extra = current_set - stored_set
    result_notes = {note.strip() for note in output.memory_notes}
    return extra.issubset(result_notes)


class TaskResultCache:
    """SQLite-backed cache; only results already accepted by validation enter it."""

    def __init__(self, settings: Settings, db: Database) -> None:
        self._settings = settings
        self._db = db

    async def get(
        self, descriptor: CacheDescriptor, *, now: datetime | None = None
    ) -> WorkerOutput | None:
        current = now or utc_now()
        await self.purge_expired(now=current)
        row = await self._db.fetchone(
            "SELECT result_json, expires_at, memory_context_json "
            "FROM task_result_cache WHERE cache_key = ?",
            (descriptor.cache_key,),
        )
        if row is None:
            return None
        try:
            expires_at = datetime.fromisoformat(str(row["expires_at"]))
        except ValueError:
            return None
        if expires_at <= current:
            await self._db.execute(
                "DELETE FROM task_result_cache WHERE cache_key = ?",
                (descriptor.cache_key,),
            )
            return None
        try:
            output = WorkerOutput.model_validate_json(row["result_json"])
        except Exception:  # noqa: BLE001 - corrupted row behaves as a miss
            return None
        try:
            stored_notes = json.loads(row["memory_context_json"])
            if not isinstance(stored_notes, list) or not _memory_compatible(
                stored_notes, descriptor.memory_notes, output
            ):
                return None
        except (TypeError, ValueError):
            return None
        await self._db.execute(
            "UPDATE task_result_cache SET last_hit_at = ?, hit_count = hit_count + 1 "
            "WHERE cache_key = ?",
            (current.isoformat(), descriptor.cache_key),
        )
        return output

    async def put(
        self,
        descriptor: CacheDescriptor,
        output: WorkerOutput,
        *,
        task_id: str | None = None,
        now: datetime | None = None,
    ) -> bool:
        if not cache_safe_result(output):
            return False
        current = now or utc_now()
        expires_at = current + timedelta(seconds=self._settings.task_cache_ttl_seconds)
        if expires_at <= current:
            return False
        await self.purge_expired(now=current)
        await self._db.execute(
            "INSERT OR REPLACE INTO task_result_cache "
            "(cache_key, task_key, context_hash, memory_context_json, provider, model, prompt_version, "
            "params_json, result_json, created_at, expires_at, last_hit_at, hit_count) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 0)",
            (
                descriptor.cache_key,
                descriptor.task_key,
                descriptor.context_hash,
                json.dumps(list(descriptor.memory_notes), ensure_ascii=False),
                descriptor.provider,
                descriptor.model,
                descriptor.prompt_version,
                descriptor.params_json,
                output.model_dump_json(),
                current.isoformat(),
                expires_at.isoformat(),
            ),
        )
        max_entries = self._settings.task_cache_max_entries
        if max_entries > 0:
            await self._db.execute(
                "DELETE FROM task_result_cache WHERE cache_key NOT IN ("
                "SELECT cache_key FROM task_result_cache "
                "ORDER BY created_at DESC, rowid DESC LIMIT ?)",
                (max_entries,),
            )
        return True

    async def purge_expired(self, *, now: datetime | None = None) -> None:
        current = now or utc_now()
        await self._db.execute(
            "DELETE FROM task_result_cache WHERE expires_at <= ?",
            (current.isoformat(),),
        )


__all__ = [
    "WORKER_PROMPT_VERSION",
    "CacheDescriptor",
    "TaskResultCache",
    "build_cache_descriptor",
    "cache_safe_messages",
    "cache_safe_result",
]
