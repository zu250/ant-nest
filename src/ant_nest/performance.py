"""On-demand performance summary computed from the local ledger.

This module never calls a model: it only re-aggregates timestamps, usage and
Ollama timing metadata already stored in SQLite.
"""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal
from typing import Any

from ant_nest.schemas import Goal, LLMCallRecord, LLMPurpose
from ant_nest.token_stats import format_token_usage_lines, summarize_token_usage

_DEEPSEEK_PROVIDER = "deepseek"
_LOCAL_PROVIDER = "ollama"
_COLD_LOAD_THRESHOLD_MS = 500
_PHASE_GROUPS: tuple[tuple[str, tuple[LLMPurpose, ...]], ...] = (
    ("plan", (LLMPurpose.QUEEN_PLAN, LLMPurpose.QUEEN_PLAN_REPAIR)),
    ("worker", (LLMPurpose.WORKER_EXECUTE,)),
    ("review", (LLMPurpose.QUEEN_REVIEW,)),
    ("synthesis", (LLMPurpose.QUEEN_SYNTHESIZE,)),
)
_PHASE_LABELS = {
    "plan": "蚁后规划",
    "worker": "工蚁执行",
    "review": "蚁后验收",
    "synthesis": "最终综合",
    "other": "其他",
}


def _ns_to_ms(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return max(0, int(value) // 1_000_000)
    except (TypeError, ValueError):
        return None


def _summary(records: Sequence[LLMCallRecord]) -> dict[str, Any]:
    return {
        "calls": len(records),
        "failed_calls": sum(1 for record in records if record.status.value == "failed"),
        "duration_ms": sum(int(record.duration_ms or 0) for record in records),
        "input_tokens": sum(record.usage.input_tokens for record in records),
        "cached_input_tokens": sum(record.usage.cached_input_tokens for record in records),
        "output_tokens": sum(record.usage.output_tokens for record in records),
        "reasoning_tokens": sum(record.usage.reasoning_tokens for record in records),
        "cost_usd": str(sum((record.cost.total_cost_usd for record in records), Decimal("0"))),
    }


def build_performance_report(
    goal: Goal, records: Sequence[LLMCallRecord]
) -> dict[str, Any]:
    """Build a JSON-serialisable summary from the target's existing records."""
    end_time = goal.finished_at or goal.updated_at
    total_ms = max(0, int((end_time - goal.created_at).total_seconds() * 1000))
    by_purpose: dict[LLMPurpose, list[LLMCallRecord]] = {}
    for record in records:
        by_purpose.setdefault(record.purpose, []).append(record)

    phases: dict[str, dict[str, Any]] = {}
    assigned: set[LLMPurpose] = set()
    for name, purposes in _PHASE_GROUPS:
        group = [record for purpose in purposes for record in by_purpose.get(purpose, ())]
        phases[name] = _summary(group)
        assigned.update(purposes)
    phases["other"] = _summary(
        [record for record in records if record.purpose not in assigned]
    )

    model_ms = sum(int(record.duration_ms or 0) for record in records)
    local = [record for record in records if record.provider == _LOCAL_PROVIDER]
    local_timing = {
        "calls": len(local),
        "cold_calls": 0,
        "warm_calls": 0,
        "unknown_calls": 0,
        "load_ms": 0,
        "prompt_eval_ms": 0,
        "eval_ms": 0,
    }
    for record in local:
        raw = record.raw_usage or {}
        load_ms = _ns_to_ms(raw.get("load_duration"))
        if load_ms is None:
            local_timing["unknown_calls"] += 1
        elif load_ms >= _COLD_LOAD_THRESHOLD_MS:
            local_timing["cold_calls"] += 1
        else:
            local_timing["warm_calls"] += 1
        local_timing["load_ms"] += load_ms or 0
        local_timing["prompt_eval_ms"] += _ns_to_ms(raw.get("prompt_eval_duration")) or 0
        local_timing["eval_ms"] += _ns_to_ms(raw.get("eval_duration")) or 0

    deepseek = [record for record in records if record.provider == _DEEPSEEK_PROVIDER]
    deepseek_summary = _summary(deepseek)
    token_stats = summarize_token_usage(records)
    tasks: dict[str, dict[str, Any]] = {}
    for task_id in sorted({record.task_id for record in records if record.task_id}):
        task_records = [record for record in records if record.task_id == task_id]
        task_cloud = [
            record for record in task_records if record.provider == _DEEPSEEK_PROVIDER
        ]
        task_local = [
            record for record in task_records if record.provider == _LOCAL_PROVIDER
        ]
        cloud_summary = _summary(task_cloud)
        tasks[task_id] = {
            "calls": len(task_records),
            "cloud_calls": len(task_cloud),
            "local_calls": len(task_local),
            "cloud_input_tokens": cloud_summary["input_tokens"],
            "cloud_output_tokens": cloud_summary["output_tokens"],
            "cloud_cached_input_tokens": cloud_summary["cached_input_tokens"],
            "cloud_reasoning_tokens": cloud_summary["reasoning_tokens"],
            "local_input_tokens": sum(r.usage.input_tokens for r in task_local),
            "local_output_tokens": sum(r.usage.output_tokens for r in task_local),
            "duration_ms": sum(int(record.duration_ms or 0) for record in task_records),
        }
    return {
        "goal_id": goal.id,
        "status": goal.status.value,
        "total_ms": total_ms,
        "model_ms": model_ms,
        "non_model_ms": max(0, total_ms - model_ms),
        "phases": phases,
        "deepseek_calls": deepseek_summary["calls"],
        "deepseek_failed_calls": deepseek_summary["failed_calls"],
        "cloud_input_tokens": deepseek_summary["input_tokens"],
        "cloud_output_tokens": deepseek_summary["output_tokens"],
        "cloud_cached_input_tokens": deepseek_summary["cached_input_tokens"],
        "cloud_cache_miss_input_tokens": deepseek_summary["input_tokens"] - deepseek_summary["cached_input_tokens"],
        "cloud_reasoning_tokens": deepseek_summary["reasoning_tokens"],
        "token_stats": token_stats,
        "local_calls": len(local),
        "local_timing": local_timing,
        "tasks": tasks,
        "unavailable": [
            "first_response_ms",
            "worker_queue_ms",
            "resource_samples",
        ],
    }


def format_performance_report(report: dict[str, Any]) -> str:
    """Render a concise human-readable report for the ``perf`` command."""
    def seconds(ms: int) -> str:
        return f"{ms / 1000:.2f}s"

    lines = [
        "ANT NEST 性能账本（仅本地记录，不调用模型）",
        f"目标：{report['goal_id']}  状态：{report['status']}",
        f"总耗时：{seconds(report['total_ms'])}；模型调用合计：{seconds(report['model_ms'])}；"
        f"其余开销：{seconds(report['non_model_ms'])}",
        "",
        "阶段汇总：",
    ]
    for name in ("plan", "worker", "review", "synthesis", "other"):
        item = report["phases"][name]
        lines.append(
            f"- {_PHASE_LABELS[name]}：{item['calls']} 次（失败 {item['failed_calls']}），"
            f"{seconds(item['duration_ms'])}；输入 {item['input_tokens']} "
            f"(缓存 {item['cached_input_tokens']})，输出 {item['output_tokens']}，"
            f"推理 {item['reasoning_tokens']}，${item['cost_usd']}"
        )
    local = report["local_timing"]
    tasks = report.get("tasks") or {}
    token_lines = format_token_usage_lines(report["token_stats"])
    lines += [
        "",
        f"DeepSeek 调用：{report['deepseek_calls']} 次（失败 {report['deepseek_failed_calls']}）；"
        f"云端输入 {report['cloud_input_tokens']}，输出 {report['cloud_output_tokens']}，"
        f"缓存 {report['cloud_cached_input_tokens']}，推理 {report['cloud_reasoning_tokens']}",
        f"本地模型调用：{report['local_calls']} 次；冷启动 {local['cold_calls']}，"
        f"热态 {local['warm_calls']}，未知 {local['unknown_calls']}；"
        f"加载 {local['load_ms']}ms，prompt {local['prompt_eval_ms']}ms，生成 {local['eval_ms']}ms",
        "",
        "按 Provider 分类的 API Token 统计：",
        *token_lines,
        "",
        "暂未持久化：" + "、".join(report["unavailable"]),
    ]
    if tasks:
        lines += ["", "任务级云端 Token（输入/输出）："]
        for task_id, item in tasks.items():
            lines.append(
                f"- {task_id}：输入 {item['cloud_input_tokens']} / 输出 "
                f"{item['cloud_output_tokens']}；云端调用 {item['cloud_calls']}，"
                f"本地调用 {item['local_calls']}"
            )
    return "\n".join(lines)


__all__ = ["build_performance_report", "format_performance_report"]
