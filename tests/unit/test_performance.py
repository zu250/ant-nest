"""Tests for the local, model-free performance ledger summary."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

from ant_nest.performance import build_performance_report, format_performance_report
from ant_nest.schemas import (
    CostBreakdown,
    Goal,
    GoalStatus,
    LLMCallRecord,
    LLMPurpose,
    TokenUsage,
)


def test_performance_report_aggregates_ledger_and_cold_warm() -> None:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    goal = Goal(
        prompt="测试目标",
        title="测试目标",
        status=GoalStatus.COMPLETED,
        created_at=start,
        updated_at=start + timedelta(seconds=6),
        finished_at=start + timedelta(seconds=6),
    )
    common = {
        "goal_id": goal.id,
        "started_at": start,
        "finished_at": start + timedelta(seconds=1),
    }
    records = [
        LLMCallRecord(
            **common,
            purpose=LLMPurpose.QUEEN_PLAN,
            provider="deepseek",
            model="deepseek-v4-pro",
            usage=TokenUsage(
                input_tokens=100,
                cached_input_tokens=50,
                output_tokens=20,
                reasoning_tokens=10,
            ),
            cost=CostBreakdown(api_cost_usd=Decimal("0.01")),
            duration_ms=1000,
        ),
        LLMCallRecord(
            **common,
            task_id="t_demo",
            purpose=LLMPurpose.WORKER_EXECUTE,
            provider="ollama",
            model="qwen2.5:3b",
            usage=TokenUsage(input_tokens=50, output_tokens=10),
            duration_ms=2000,
            raw_usage={
                "load_duration": 6_000_000_000,
                "prompt_eval_duration": 1_000_000_000,
                "eval_duration": 500_000_000,
            },
        ),
        LLMCallRecord(
            **common,
            task_id="t_demo",
            purpose=LLMPurpose.QUEEN_REVIEW,
            provider="deepseek",
            model="deepseek-flash",
            usage=TokenUsage(input_tokens=30, output_tokens=5),
            duration_ms=500,
        ),
        LLMCallRecord(
            **common,
            purpose=LLMPurpose.QUEEN_SYNTHESIZE,
            provider="deepseek",
            model="deepseek-v4-pro",
            usage=TokenUsage(input_tokens=20, output_tokens=5),
            duration_ms=500,
        ),
    ]

    report = build_performance_report(goal, records)

    assert report["total_ms"] == 6000
    assert report["model_ms"] == 4000
    assert report["non_model_ms"] == 2000
    assert report["phases"]["plan"]["calls"] == 1
    assert report["phases"]["plan"]["duration_ms"] == 1000
    assert report["phases"]["worker"]["calls"] == 1
    assert report["phases"]["review"]["duration_ms"] == 500
    assert report["phases"]["synthesis"]["duration_ms"] == 500
    assert report["deepseek_calls"] == 3
    assert report["cloud_input_tokens"] == 150
    assert report["cloud_output_tokens"] == 30
    assert report["local_calls"] == 1
    assert report["local_timing"]["cold_calls"] == 1
    assert report["local_timing"]["warm_calls"] == 0
    assert report["local_timing"]["load_ms"] == 6000
    assert report["local_timing"]["prompt_eval_ms"] == 1000
    assert report["local_timing"]["eval_ms"] == 500
    assert report["tasks"]["t_demo"]["cloud_calls"] == 1
    assert report["tasks"]["t_demo"]["local_calls"] == 1
    assert report["tasks"]["t_demo"]["cloud_input_tokens"] == 30
    assert report["tasks"]["t_demo"]["cloud_output_tokens"] == 5
    assert report["tasks"]["t_demo"]["local_input_tokens"] == 50
    assert report["unavailable"] == [
        "first_response_ms",
        "worker_queue_ms",
        "resource_samples",
    ]

    text = format_performance_report(report)
    assert "总耗时：6.00s" in text
    assert "冷启动 1" in text
    assert "暂未持久化" in text
    assert "任务级云端 Token" in text
