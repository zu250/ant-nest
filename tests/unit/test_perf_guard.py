"""Unit tests for the performance regression guard (no model calls)."""

from __future__ import annotations

from ant_nest.perf_guard import evaluate_regression, summarize_runs


def _run(
    category: str,
    *,
    cloud_in: int,
    cloud_out: int,
    calls: int = 2,
    local: int = 1,
    ok: bool = True,
) -> dict[str, object]:
    return {
        "category": category,
        "ok": ok,
        "wall_ms": 1000,
        "ttft_ms": 500,
        "cloud_calls": calls,
        "cloud_input_tokens": cloud_in,
        "cloud_output_tokens": cloud_out,
        "local_calls": local,
        "tasks_planned": 1,
        "worker_attempts": 1,
        "max_concurrency": 1,
    }


def _report(runs: list[dict[str, object]]) -> dict[str, object]:
    return {"label": "synthetic", "runs": runs}


def test_summary_reports_mean_median_and_p95() -> None:
    summary = summarize_runs([
        _run("simple", cloud_in=10, cloud_out=10),
        _run("simple", cloud_in=20, cloud_out=10),
        _run("simple", cloud_in=30, cloud_out=10),
    ])
    overall = summary["overall"]
    assert overall["cloud_tokens"]["mean"] == 30.0
    assert overall["cloud_tokens"]["median"] == 30.0
    assert overall["cloud_tokens"]["p95"] == 39.0
    assert overall["completion_rate"] == 1.0
    assert summary["simple"]["cloud_input_tokens"]["median"] == 20.0


def test_guard_passes_without_token_call_or_completion_regression() -> None:
    base = _report([_run("simple", cloud_in=100, cloud_out=50), _run("medium", cloud_in=200, cloud_out=100)])
    candidate = _report([_run("simple", cloud_in=20, cloud_out=10, calls=1, local=0), _run("medium", cloud_in=150, cloud_out=70, calls=2)])
    result = evaluate_regression(base, candidate)
    assert result["passed"] is True
    assert result["failures"] == []


def test_guard_fails_on_token_and_call_increase() -> None:
    base = _report([_run("simple", cloud_in=100, cloud_out=50)])
    more_tokens = evaluate_regression(
        base, _report([_run("simple", cloud_in=200, cloud_out=50)])
    )
    assert more_tokens["passed"] is False
    more_calls = evaluate_regression(
        base, _report([_run("simple", cloud_in=100, cloud_out=50, calls=4)])
    )
    assert more_calls["passed"] is False


def test_guard_fails_on_p95_and_completion_regression() -> None:
    base = _report([
        _run("simple", cloud_in=100, cloud_out=50),
        _run("simple", cloud_in=100, cloud_out=50),
        _run("simple", cloud_in=300, cloud_out=50),
    ])
    candidate = _report([
        _run("simple", cloud_in=100, cloud_out=50),
        _run("simple", cloud_in=100, cloud_out=50),
        _run("simple", cloud_in=100, cloud_out=50, ok=False),
    ])
    # Mean decreases but completion and p95 (max) still must not worsen.
    assert evaluate_regression(base, candidate)["passed"] is False
    mixed = _report([
        _run("simple", cloud_in=100, cloud_out=50),
        _run("simple", cloud_in=100, cloud_out=50),
        _run("simple", cloud_in=350, cloud_out=50),
    ])
    result = evaluate_regression(base, mixed)
    assert result["passed"] is False
    assert any("p95" in item for item in result["failures"])
