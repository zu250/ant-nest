"""Offline regression guard for the performance benchmark reports."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from statistics import mean, median
from typing import Any


def _p95(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * 0.95
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _metric(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "p95": None}
    return {
        "n": len(values),
        "mean": round(mean(values), 3),
        "median": round(median(values), 3),
        "p95": round(_p95(values) or 0.0, 3),
    }


def _run_value(run: dict[str, Any], metric: str) -> float | None:
    if metric == "cloud_tokens":
        return float(run.get("cloud_input_tokens", 0)) + float(run.get("cloud_output_tokens", 0))
    value = run.get(metric)
    return float(value) if value is not None else None


METRICS = (
    "wall_ms", "ttft_ms", "cloud_calls", "cloud_input_tokens", "cloud_output_tokens",
    "cloud_tokens", "local_calls", "tasks_planned", "worker_attempts", "max_concurrency",
)


def summarize_runs(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        groups["overall"].append(run)
        groups[str(run.get("category", "unknown"))].append(run)
    result: dict[str, Any] = {}
    for name, group in groups.items():
        metrics: dict[str, Any] = {}
        for metric in METRICS:
            values = [value for run in group if (value := _run_value(run, metric)) is not None]
            metrics[metric] = _metric(values)
        metrics["completion_rate"] = round(
            sum(1 for run in group if run.get("ok")) / len(group), 4
        )
        result[name] = metrics
    return result


def evaluate_regression(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, Any]:
    """Enforce the token/call/completion gates; return failures, never raise."""
    base = summarize_runs(baseline.get("runs", []))
    cand = summarize_runs(candidate.get("runs", []))
    failures: list[str] = []
    warnings: list[str] = []
    for group in ("overall", "simple", "medium", "complex"):
        if group not in base and group not in cand:
            continue
        b = base.get(group, {})
        c = cand.get(group, {})
        for metric in ("cloud_tokens", "cloud_input_tokens", "cloud_output_tokens"):
            for stat in ("mean", "p95"):
                bv = b.get(metric, {}).get(stat)
                cv = c.get(metric, {}).get(stat)
                if bv is not None and cv is not None and cv > bv:
                    failures.append(
                        f"{group}.{metric}.{stat}: {cv} > baseline {bv}"
                    )
        for metric in ("cloud_calls",):
            for stat in ("mean", "p95"):
                bv = b.get(metric, {}).get(stat)
                cv = c.get(metric, {}).get(stat)
                if bv is not None and cv is not None and cv > bv:
                    failures.append(
                        f"{group}.{metric}.{stat}: {cv} > baseline {bv}"
                    )
        bv = b.get("completion_rate")
        cv = c.get("completion_rate")
        if bv is not None and cv is not None and cv < bv:
            failures.append(f"{group}.completion_rate: {cv} < baseline {bv}")
        # Local calls are tracked separately; an increase is a warning, not a
        # hard token gate, because they consume local compute rather than API.
        bl = b.get("local_calls", {}).get("mean")
        cl = c.get("local_calls", {}).get("mean")
        if bl is not None and cl is not None and cl > bl:
            warnings.append(f"{group}.local_calls.mean increased: {cl} > {bl}")
    return {"passed": not failures, "failures": failures, "warnings": warnings}


__all__ = ["summarize_runs", "evaluate_regression"]
