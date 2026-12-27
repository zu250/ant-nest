"""Offline tests for provider-aware token statistics and Python quality gate."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

from ant_nest.config import Settings
from ant_nest.quality_gate import assess_worker_output
from ant_nest.schemas import (
    CostBreakdown,
    ExecutionMode,
    Goal,
    LLMCallRecord,
    LLMPurpose,
    OutputFormat,
    Task,
    TokenUsage,
)
from ant_nest.token_stats import provider_kind, summarize_token_usage


def _record(provider: str, purpose: LLMPurpose, *, input_tokens: int, cached: int = 0,
            output_tokens: int = 0, attempt_no: int = 1, failed: bool = False,
            raw_usage: dict | None = None) -> LLMCallRecord:
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return LLMCallRecord(
        goal_id="g_stats",
        purpose=purpose,
        provider=provider,
        model="deepseek-flash" if provider == "deepseek" else "qwen2.5:3b",
        usage=TokenUsage(
            input_tokens=input_tokens, cached_input_tokens=cached,
            output_tokens=output_tokens,
        ),
        cost=CostBreakdown(api_cost_usd=Decimal("0.01") if provider == "deepseek" else Decimal("0")),
        attempt_no=attempt_no,
        status="failed" if failed else "succeeded",
        error_code="provider_transient_error" if failed else None,
        error_message="failed" if failed else None,
        raw_usage=raw_usage,
        started_at=now,
        finished_at=now,
    )


def test_provider_kind_and_token_stats_keep_cached_tokens_in_prompt_total() -> None:
    records = [
        _record("deepseek", LLMPurpose.QUEEN_PLAN, input_tokens=100, cached=60, output_tokens=40),
        _record("deepseek", LLMPurpose.QUEEN_REVIEW, input_tokens=50, cached=10, output_tokens=10, attempt_no=2),
        _record("deepseek", LLMPurpose.QUEEN_REVIEW, input_tokens=0, failed=True, raw_usage={"usage_unavailable": True}),
        _record("ollama", LLMPurpose.WORKER_EXECUTE, input_tokens=80, cached=20, output_tokens=20),
        _record("offline_demo", LLMPurpose.QUEEN_PLAN, input_tokens=10, output_tokens=5),
    ]
    summary = summarize_token_usage(records)
    totals = summary["totals"]
    assert provider_kind("ollama") == "local"
    assert provider_kind("offline_demo") == "non_api"
    assert provider_kind("openai_compat") == "cloud"
    assert totals["cloud_calls"] == 3
    assert totals["local_calls"] == 1
    assert totals["non_api_calls"] == 1
    assert totals["prompt_tokens"] == 240
    assert totals["prompt_cache_hit_tokens"] == 90
    assert totals["prompt_cache_miss_tokens"] == 150
    assert totals["completion_tokens"] == 75
    assert totals["total_tokens"] == 315
    assert totals["failed_calls"] == 1
    assert totals["usage_unavailable_calls"] == 1
    assert summary["by_role"]["planner"]["calls"] == 2
    assert summary["by_role"]["retry"]["calls"] == 1
    assert summary["by_role"]["reviewer"]["calls"] == 1
    assert summary["by_role"]["other"]["calls"] == 1
    assert summary["by_provider"]["ollama"]["calls"] == 1
    assert summary["by_purpose"]["queen_plan"]["cloud_calls"] == 1


def _quality_task(goal: Goal, *, description: str = "整理太阳能的优势", complexity: int = 2,
                  output_format: OutputFormat = OutputFormat.MARKDOWN) -> Task:
    return Task(
        goal_id=goal.id, title="测试任务", description=description,
        acceptance_criteria=["给出完整结果"], complexity=complexity,
        output_format=output_format,
    )


def test_quality_gate_passes_normal_balanced_text_and_requires_cloud_for_code() -> None:
    settings = Settings(_env_file=None)
    goal = Goal(prompt="测试", title="测试", execution_mode=ExecutionMode.BALANCED)
    text_task = _quality_task(goal)
    content = "太阳能清洁、可再生，适合分布式发电；缺点是受天气影响，需要储能配套。"
    assessment = assess_worker_output(goal, text_task, content, settings)
    assert assessment.approved is True
    assert assessment.needs_cloud_review is False
    code_task = _quality_task(goal, description="请写一个 Python 函数并给出断言测试")
    code = "```python\ndef add(a, b):\n    return a + b\n```\n" + "说明" * 20
    code_assessment = assess_worker_output(goal, code_task, code, settings)
    assert code_assessment.approved is True
    assert code_assessment.needs_cloud_review is True


def test_quality_gate_rejects_syntax_error_refusal_and_short_text() -> None:
    settings = Settings(_env_file=None)
    goal = Goal(prompt="测试", title="测试", execution_mode=ExecutionMode.DEEP)
    code_task = _quality_task(goal, description="Python 代码")
    bad = assess_worker_output(goal, code_task, "```python\ndef add(:\n```", settings)
    assert bad.approved is False
    assert {issue.code for issue in bad.issues} >= {"invalid_python_syntax"}
    text_task = _quality_task(goal, complexity=1)
    refused = assess_worker_output(goal, text_task, "抱歉，我无法完成这个任务。", settings)
    assert refused.approved is False
    short = assess_worker_output(goal, text_task, "太短", settings)
    assert short.approved is False
