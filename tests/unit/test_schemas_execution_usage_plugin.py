"""Tests for execution, usage/budget and plugin schemas."""

from __future__ import annotations

import hashlib
from datetime import timedelta
from decimal import Decimal

import pytest
from pydantic import ValidationError

from ant_nest.schemas import (
    Artifact,
    ArtifactKind,
    ArtifactStatus,
    BudgetState,
    CostBreakdown,
    LLMCallRecord,
    LLMCallStatus,
    LLMPurpose,
    MemoryEntry,
    MemoryKind,
    MemoryStatus,
    PluginCapability,
    PluginManifest,
    TokenUsage,
    ToolRisk,
    ToolSpec,
    ValidationIssue,
    ValidationRecord,
    ValidationResult,
    ValidationVerdict,
    ValidatorKind,
    WorkerOutput,
    utc_now,
)


def _task_artifact(**overrides: object) -> Artifact:
    data: dict[str, object] = {
        "goal_id": "g_demo",
        "task_id": "tsk_demo",
        "run_id": "run_demo",
        "kind": ArtifactKind.TASK_OUTPUT,
        "title": "任务成果",
        "content": "hello 世界",
    }
    data.update(overrides)
    return Artifact(**data)  # type: ignore[arg-type]


# ------------------------------------------------------------------ WorkerOutput / Artifact / Memory
def test_worker_output_normalizes_and_forbids_extra_fields() -> None:
    output = WorkerOutput(
        summary=" 摘要 ",
        content=" 正文 ",
        memory_notes=[" 要点一 ", "要点一", "要点二"],
    )
    assert output.summary == "摘要"
    assert output.content == "正文"
    assert output.memory_notes == ["要点一", "要点二"]

    payload = output.model_dump(mode="json")
    assert WorkerOutput.model_validate(payload) == output

    with pytest.raises(ValidationError):
        WorkerOutput(summary="摘要", content="   ")
    with pytest.raises(ValidationError):
        WorkerOutput(summary="摘要", content="正文", memory_notes=["ok", ""])
    with pytest.raises(ValidationError):
        WorkerOutput(
            summary="摘要",
            content="正文",
            memory_notes=[f"note-{index}" for index in range(6)],
        )
    with pytest.raises(ValidationError):
        WorkerOutput(summary="摘要", content="正文", extra_field="x")  # type: ignore[call-arg]


def test_artifact_kind_rules_and_computed_sha256() -> None:
    artifact = _task_artifact()
    expected_hash = hashlib.sha256("hello 世界".encode("utf-8")).hexdigest()

    assert artifact.status is ArtifactStatus.DRAFT
    assert artifact.sha256 == expected_hash
    assert artifact.model_dump()["sha256"] == expected_hash

    artifact.content = "changed"
    assert artifact.sha256 == hashlib.sha256(b"changed").hexdigest()

    accepted = _task_artifact(status=ArtifactStatus.ACCEPTED)
    assert accepted.status is ArtifactStatus.ACCEPTED

    final = Artifact(
        goal_id="g_demo",
        kind=ArtifactKind.FINAL,
        title="最终交付物",
        status=ArtifactStatus.FINAL,
        content="最终结果",
    )
    assert final.sha256 == hashlib.sha256("最终结果".encode("utf-8")).hexdigest()
    assert final.task_id is None and final.run_id is None

    with pytest.raises(ValidationError, match="task_id 与 run_id"):
        Artifact(
            goal_id="g_demo",
            kind=ArtifactKind.TASK_OUTPUT,
            title="缺少绑定",
            content="内容",
        )
    with pytest.raises(ValidationError, match="不能使用 final"):
        _task_artifact(status=ArtifactStatus.FINAL)
    with pytest.raises(ValidationError, match="状态必须为 final"):
        Artifact(
            goal_id="g_demo",
            kind=ArtifactKind.FINAL,
            title="最终交付物",
            content="最终结果",
        )
    with pytest.raises(ValidationError, match="不能绑定"):
        Artifact(
            goal_id="g_demo",
            task_id="tsk_demo",
            kind=ArtifactKind.FINAL,
            title="最终交付物",
            status=ArtifactStatus.FINAL,
            content="最终结果",
        )
    with pytest.raises(ValidationError):
        _task_artifact(media_type="not-a-mime-type")
    with pytest.raises(ValidationError):
        _task_artifact(extra_field="x")


def test_memory_entry_rules_and_tags() -> None:
    now = utc_now()
    entry = MemoryEntry(
        goal_id="g_demo",
        task_id="tsk_demo",
        kind=MemoryKind.NOTE,
        content="  共享结论  ",
        status=MemoryStatus.PROPOSED,
        tags=[" a ", "a", "b"],
    )
    assert entry.content == "共享结论"
    assert entry.tags == ["a", "b"]
    assert entry.id.startswith("mem_")

    verified = MemoryEntry(
        goal_id="g_demo",
        content="用户约束",
        kind=MemoryKind.CONSTRAINT,
        status=MemoryStatus.VERIFIED,
        created_at=now - timedelta(seconds=1),
        verified_at=now,
    )
    assert verified.task_id is None
    assert verified.kind is MemoryKind.CONSTRAINT

    with pytest.raises(ValidationError, match="verified_at"):
        MemoryEntry(
            goal_id="g_demo",
            content="错误时间",
            created_at=now,
            verified_at=now - timedelta(seconds=1),
        )
    with pytest.raises(ValidationError):
        MemoryEntry(goal_id="g_demo", content="标签过多", tags=[f"t{i}" for i in range(9)])
    with pytest.raises(ValidationError):
        MemoryEntry(goal_id="g_demo", content="空标签", tags=["ok", " "])
    with pytest.raises(ValidationError):
        MemoryEntry(goal_id="g_demo", content="未知字段", extra_field="x")  # type: ignore[call-arg]


# ------------------------------------------------------------------ validation
def test_validation_result_issue_and_record() -> None:
    issue = ValidationIssue(
        code="missing_section",
        message="缺少结论章节",
        criterion="报告包含结论",
        evidence="正文中没有结论",
    )
    rejected = ValidationResult(
        approved=False, score=40, issues=[issue], feedback="请补充结论后重新提交"
    )
    assert rejected.verdict is ValidationVerdict.REVISE

    approved = ValidationResult(approved=True, score=95)
    assert approved.verdict is ValidationVerdict.APPROVED
    assert approved.feedback == ""
    assert approved.issues == []

    with pytest.raises(ValidationError, match="issues 或 feedback"):
        ValidationResult(approved=False, score=10)
    with pytest.raises(ValidationError):
        ValidationResult(approved=True, score=101)
    with pytest.raises(ValidationError):
        ValidationIssue(code="Bad Code", message="错误码格式")
    with pytest.raises(ValidationError):
        ValidationIssue(code="valid_code", message="   ")

    record = ValidationRecord.from_result(
        rejected,
        goal_id="g_demo",
        task_id="tsk_demo",
        run_id="run_demo",
        artifact_id="art_demo",
        attempt_no=1,
        validator=ValidatorKind.QUEEN_REVIEW,
    )
    assert record.id.startswith("val_")
    assert record.verdict is ValidationVerdict.REVISE
    assert record.validator_name == "queen_review"
    assert record.score == 40
    assert record.issues == [issue]

    contract_record = ValidationRecord.from_result(
        ValidationResult(
            approved=False,
            score=0,
            issues=[ValidationIssue(code="empty_content", message="内容为空")],
        ),
        goal_id="g_demo",
        task_id="tsk_demo",
        run_id="run_demo",
        artifact_id="art_demo",
        attempt_no=2,
        validator=ValidatorKind.CONTRACT,
        validator_name="contract_v1",
    )
    assert contract_record.validator_name == "contract_v1"
    assert contract_record.verdict is ValidationVerdict.REVISE

    with pytest.raises(ValidationError, match="issues 或 feedback"):
        ValidationRecord(
            goal_id="g_demo",
            task_id="tsk_demo",
            run_id="run_demo",
            artifact_id="art_demo",
            attempt_no=1,
            validator=ValidatorKind.QUEEN_REVIEW,
            validator_name="queen_review",
            verdict=ValidationVerdict.REVISE,
        )
    with pytest.raises(ValidationError):
        ValidationRecord(
            goal_id="g_demo",
            task_id="tsk_demo",
            run_id="run_demo",
            artifact_id="art_demo",
            attempt_no=1,
            validator=ValidatorKind.CONTRACT,
            validator_name="contract",
            verdict=ValidationVerdict.APPROVED,
            extra_field="x",  # type: ignore[call-arg]
        )


# ------------------------------------------------------------------ usage / budget / calls
def test_token_usage_cost_and_budget_state() -> None:
    usage = TokenUsage(
        input_tokens=100, cached_input_tokens=40, output_tokens=20, reasoning_tokens=5
    )
    assert usage.uncached_input_tokens == 60
    assert usage.total_tokens == 120
    assert usage.model_dump()["total_tokens"] == 120

    with pytest.raises(ValidationError, match="cached_input_tokens"):
        TokenUsage(input_tokens=10, cached_input_tokens=11)
    with pytest.raises(ValidationError):
        TokenUsage(output_tokens=-1)

    cost = CostBreakdown(
        api_cost_usd=Decimal("0.10"), compute_cost_usd=Decimal("0.02")
    )
    assert cost.total_cost_usd == Decimal("0.12")
    assert cost.currency == "USD"
    assert cost.model_dump()["total_cost_usd"] == Decimal("0.12")

    with pytest.raises(ValidationError):
        CostBreakdown(api_cost_usd=Decimal("-0.01"))

    budget = BudgetState(
        goal_id="g_demo",
        budget_usd=Decimal("10"),
        token_budget=1000,
        spent_usd=Decimal("3"),
        reserved_usd=Decimal("2.5"),
        spent_tokens=400,
        reserved_tokens=100,
    )
    assert budget.usd_unlimited is False
    assert budget.tokens_unlimited is False
    assert budget.remaining_usd == Decimal("4.5")
    assert budget.remaining_tokens == 500

    unlimited = BudgetState(goal_id="g_demo")
    assert unlimited.usd_unlimited is True
    assert unlimited.tokens_unlimited is True
    assert unlimited.remaining_usd is None
    assert unlimited.remaining_tokens is None

    overspent = BudgetState(
        goal_id="g_demo",
        budget_usd=Decimal("1"),
        spent_usd=Decimal("3"),
        token_budget=10,
        spent_tokens=20,
        reserved_tokens=5,
    )
    assert overspent.remaining_usd == Decimal("0")
    assert overspent.remaining_tokens == 0


def test_llm_call_record_consistency_and_serialization() -> None:
    now = utc_now()
    usage = TokenUsage(input_tokens=100, cached_input_tokens=40, output_tokens=20)
    cost = CostBreakdown(api_cost_usd=Decimal("0.10"), compute_cost_usd=Decimal("0.02"))

    record = LLMCallRecord(
        goal_id="g_demo",
        task_id="tsk_demo",
        run_id="run_demo",
        purpose=LLMPurpose.WORKER_EXECUTE,
        provider="ollama",
        model="configured-local-model",
        usage=usage,
        cost=cost,
        started_at=now,
        finished_at=now + timedelta(seconds=2),
        duration_ms=2000,
        request_id="req-1",
        raw_usage={"eval_count": 20},
    )
    payload = record.model_dump(mode="json")
    assert payload["purpose"] == "worker_execute"
    assert payload["usage"]["total_tokens"] == 120
    assert payload["cost"]["total_cost_usd"] == "0.12"
    assert payload["raw_usage"] == {"eval_count": 20}
    assert record.id.startswith("call_")

    planner_call = LLMCallRecord(
        goal_id="g_demo",
        purpose=LLMPurpose.QUEEN_PLAN,
        provider="deepseek",
        model="deepseek-v4-pro",
    )
    assert planner_call.task_id is None and planner_call.run_id is None
    assert planner_call.status is LLMCallStatus.SUCCEEDED
    assert planner_call.usage.total_tokens == 0

    failed = LLMCallRecord(
        goal_id="g_demo",
        purpose=LLMPurpose.QUEEN_PLAN,
        status=LLMCallStatus.FAILED,
        provider="deepseek",
        model="deepseek-v4-pro",
        error_code="provider_transient_error",
        error_message="HTTP 503",
        started_at=now,
        finished_at=now,
    )
    assert failed.status is LLMCallStatus.FAILED

    with pytest.raises(ValidationError, match="task_id"):
        LLMCallRecord(
            goal_id="g_demo",
            run_id="run_demo",
            purpose=LLMPurpose.WORKER_EXECUTE,
            provider="ollama",
            model="configured-local-model",
        )
    with pytest.raises(ValidationError, match="finished_at"):
        LLMCallRecord(
            goal_id="g_demo",
            purpose=LLMPurpose.QUEEN_PLAN,
            provider="deepseek",
            model="deepseek-v4-pro",
            started_at=now,
            finished_at=now - timedelta(seconds=1),
        )
    with pytest.raises(ValidationError, match="error_code 或 error_message"):
        LLMCallRecord(
            goal_id="g_demo",
            purpose=LLMPurpose.QUEEN_PLAN,
            status=LLMCallStatus.FAILED,
            provider="deepseek",
            model="deepseek-v4-pro",
        )
    with pytest.raises(ValidationError):
        LLMCallRecord(
            goal_id="g_demo",
            purpose="unknown_purpose",  # type: ignore[arg-type]
            provider="deepseek",
            model="deepseek-v4-pro",
        )


# ------------------------------------------------------------------ plugin
def test_plugin_manifest_validation() -> None:
    manifest = PluginManifest(
        id="demo_plugin",
        name="演示插件",
        version="1.0.0",
        description="演示用插件",
        capabilities=["tool", "tool", "validator"],
    )
    assert manifest.api_version == 1
    assert manifest.capabilities == [PluginCapability.TOOL, PluginCapability.VALIDATOR]
    assert manifest.model_dump(mode="json")["capabilities"] == ["tool", "validator"]

    for bad_id in ("Bad Id", "Aplugin", "x", "has space"):
        with pytest.raises(ValidationError):
            PluginManifest(id=bad_id, name="x", version="1.0.0")
    with pytest.raises(ValidationError):
        PluginManifest(id="demo_plugin", name="x", version="1.0.0", api_version=2)
    with pytest.raises(ValidationError):
        PluginManifest(
            id="demo_plugin", name="x", version="1.0.0", extra_field="x"  # type: ignore[call-arg]
        )


def test_tool_spec_validation() -> None:
    schema = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
        "additionalProperties": False,
    }
    tool = ToolSpec(name="word_count", description="统计文本词数", parameters_schema=schema)
    assert tool.risk is ToolRisk.READ_ONLY
    assert tool.model_dump(mode="json")["risk"] == "read_only"
    assert tool.parameters_schema == schema

    with pytest.raises(ValidationError, match="type 必须为 object"):
        ToolSpec(
            name="bad_tool",
            description="顶层不是对象",
            parameters_schema={"type": "array", "items": {"type": "string"}},
        )
    with pytest.raises(ValidationError, match="JSON"):
        ToolSpec(
            name="bad_tool",
            description="不可序列化",
            parameters_schema={"type": "object", "default": {1, 2}},
        )
    with pytest.raises(ValidationError, match="20000"):
        ToolSpec(
            name="huge_tool",
            description="Schema 过大",
            parameters_schema={"type": "object", "description": "x" * 20_001},
        )
    with pytest.raises(ValidationError):
        ToolSpec(
            name="1invalid",
            description="非法工具名",
            parameters_schema={"type": "object"},
        )
    with pytest.raises(ValidationError):
        ToolSpec(
            name="bad_risk",
            description="非法风险级别",
            parameters_schema={"type": "object"},
            risk="admin",
        )
