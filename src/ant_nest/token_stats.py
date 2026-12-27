"""Provider-aware API token statistics derived from the local ``llm_calls`` ledger.

The report keeps cached prompt tokens inside ``prompt_tokens`` (as DeepSeek
bills them) and exposes cache hit/miss separately. It never calls a model.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from decimal import Decimal
from typing import Any

from ant_nest.schemas import LLMCallRecord, LLMPurpose

LOCAL_PROVIDERS = frozenset({"ollama"})
NON_API_PROVIDERS = frozenset({"offline_demo"})

ROLE_BY_PURPOSE: dict[LLMPurpose, str] = {
    LLMPurpose.QUEEN_PLAN: "planner",
    LLMPurpose.QUEEN_PLAN_REPAIR: "retry",
    LLMPurpose.WORKER_EXECUTE: "other",
    LLMPurpose.QUEEN_REVIEW: "reviewer",
    LLMPurpose.QUEEN_SYNTHESIZE: "summarizer",
}


def provider_kind(provider: str) -> str:
    """Classify a provider name as ``local``, ``non_api`` or ``cloud``."""
    name = (provider or "").strip().lower()
    if name in LOCAL_PROVIDERS:
        return "local"
    if name in NON_API_PROVIDERS:
        return "non_api"
    return "cloud"


def is_cloud_provider(provider: str) -> bool:
    return provider_kind(provider) == "cloud"


def call_role(record: LLMCallRecord) -> str:
    """Map a persisted call to the audit role vocabulary."""
    if record.attempt_no > 1:
        return "retry"
    return ROLE_BY_PURPOSE.get(record.purpose, "other")


def _empty() -> dict[str, Any]:
    return {
        "calls": 0,
        "cloud_calls": 0,
        "local_calls": 0,
        "non_api_calls": 0,
        "failed_calls": 0,
        "usage_unavailable_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "prompt_cache_hit_tokens": 0,
        "prompt_cache_miss_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
        "api_cost_usd": Decimal("0"),
        "compute_cost_usd": Decimal("0"),
        "total_cost_usd": Decimal("0"),
    }


def _add(bucket: dict[str, Any], record: LLMCallRecord) -> None:
    bucket["calls"] += 1
    kind = provider_kind(record.provider)
    bucket[f"{kind}_calls"] += 1
    if record.status.value == "failed":
        bucket["failed_calls"] += 1
    if (record.raw_usage or {}).get("usage_unavailable"):
        bucket["usage_unavailable_calls"] += 1
    usage = record.usage
    bucket["prompt_tokens"] += usage.input_tokens
    bucket["completion_tokens"] += usage.output_tokens
    bucket["prompt_cache_hit_tokens"] += usage.cached_input_tokens
    bucket["prompt_cache_miss_tokens"] += usage.uncached_input_tokens
    bucket["reasoning_tokens"] += usage.reasoning_tokens
    bucket["total_tokens"] += usage.total_tokens
    bucket["api_cost_usd"] += record.cost.api_cost_usd
    bucket["compute_cost_usd"] += record.cost.compute_cost_usd
    bucket["total_cost_usd"] += record.cost.total_cost_usd


def _finish(bucket: dict[str, Any]) -> dict[str, Any]:
    result = dict(bucket)
    result["api_cost_usd"] = str(result["api_cost_usd"])
    result["compute_cost_usd"] = str(result["compute_cost_usd"])
    result["total_cost_usd"] = str(result["total_cost_usd"])
    prompt = result["prompt_tokens"]
    result["prompt_cache_hit_rate"] = (
        round(result["prompt_cache_hit_tokens"] / prompt, 6) if prompt else 0.0
    )
    return result


def summarize_token_usage(records: Sequence[LLMCallRecord]) -> dict[str, Any]:
    """Aggregate token/call/cost statistics by purpose, role and provider."""
    total = _empty()
    by_purpose: dict[str, dict[str, Any]] = defaultdict(_empty)
    by_role: dict[str, dict[str, Any]] = defaultdict(_empty)
    by_provider: dict[str, dict[str, Any]] = defaultdict(_empty)
    for record in records:
        _add(total, record)
        _add(by_purpose[record.purpose.value], record)
        _add(by_role[call_role(record)], record)
        _add(by_provider[record.provider], record)
    return {
        "totals": _finish(total),
        "by_purpose": {key: _finish(value) for key, value in sorted(by_purpose.items())},
        "by_role": {key: _finish(value) for key, value in sorted(by_role.items())},
        "by_provider": {key: _finish(value) for key, value in sorted(by_provider.items())},
    }


def format_token_usage_lines(summary: dict[str, Any]) -> list[str]:
    """Compact text lines for the CLI ``perf``/``usage`` output."""
    total = summary["totals"]
    lines = [
        (
            f"云端 API：{total['cloud_calls']} 次（失败 {total['failed_calls']}，"
            f"用量不可得 {total['usage_unavailable_calls']}）；"
            f"输入 {total['prompt_tokens']} = 缓存命中 {total['prompt_cache_hit_tokens']} "
            f"+ 未命中 {total['prompt_cache_miss_tokens']}；"
            f"输出 {total['completion_tokens']}；总 Token {total['total_tokens']}"
        ),
        (
            f"实际费用：API ${total['api_cost_usd']}，本地计算 ${total['compute_cost_usd']}；"
            f"本地模型调用 {total['local_calls']} 次"
        ),
        "按用途：",
    ]
    for purpose, item in summary["by_purpose"].items():
        lines.append(
            f"  - {purpose}：调用 {item['calls']}；输入 {item['prompt_tokens']} "
            f"(命中 {item['prompt_cache_hit_tokens']} / 未命中 {item['prompt_cache_miss_tokens']})，"
            f"输出 {item['completion_tokens']}，API ${item['api_cost_usd']}"
        )
    return lines


__all__ = [
    "LOCAL_PROVIDERS",
    "NON_API_PROVIDERS",
    "provider_kind",
    "is_cloud_provider",
    "call_role",
    "summarize_token_usage",
    "format_token_usage_lines",
]
