"""Offline tests for the Queen: planning, repair, review and synthesis."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from ant_nest.config import load_settings
from ant_nest.errors import OutputParseError, PlanValidationError
from ant_nest.providers import (
    ChatProvider,
    FinishReason,
    LLMGateway,
    LLMRequest,
    LLMResponse,
    MessageRole,
    ResponseFormat,
)
from ant_nest.queen import Queen
from ant_nest.schemas import (
    Artifact,
    ArtifactKind,
    ArtifactStatus,
    Goal,
    LLMPurpose,
    Task,
    TaskStatus,
    TokenUsage,
    ValidationVerdict,
)


class ScriptedProvider(ChatProvider):
    name = "deepseek"

    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.requests: list[LLMRequest] = []

    async def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if not self._outcomes:
            raise AssertionError("ScriptedProvider 没有剩余结果")
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class RecordingLedger:
    def __init__(self) -> None:
        self.records: list[Any] = []

    async def create(self, record: Any) -> Any:
        self.records.append(record)
        return record


VALID_PLAN: dict[str, Any] = {
    "summary": "先调研再总结",
    "tasks": [
        {
            "key": "T1",
            "title": "调研优势",
            "description": "收集太阳能的至少三点优势",
            "acceptance_criteria": ["至少列出三点优势"],
        },
        {
            "key": "T2",
            "title": "形成结论",
            "description": "基于 T1 的成果写出结论",
            "acceptance_criteria": ["包含明确结论"],
            "depends_on": ["T1"],
            "priority": 80,
            "complexity": 4,
        },
    ],
}


def _response(
    content: str,
    *,
    model: str = "deepseek-v4-pro",
    finish_reason: FinishReason = FinishReason.STOP,
) -> LLMResponse:
    return LLMResponse(
        provider="deepseek",
        model=model,
        content=content,
        finish_reason=finish_reason,
        usage=TokenUsage(input_tokens=20, output_tokens=10),
        request_id="req_queen_test",
    )


def _settings(monkeypatch: pytest.MonkeyPatch, **env: object) -> Any:
    for key, value in env.items():
        monkeypatch.setenv(key, str(value))
    return load_settings(env_file=None)


def _make_queen(
    monkeypatch: pytest.MonkeyPatch,
    outcomes: list[Any],
    **env: object,
) -> tuple[Queen, ScriptedProvider, RecordingLedger]:
    provider = ScriptedProvider(outcomes)
    ledger = RecordingLedger()
    gateway = LLMGateway(provider, llm_calls=ledger)  # type: ignore[arg-type]
    queen = Queen(gateway, _settings(monkeypatch, **env))
    return queen, provider, ledger


def _goal(**overrides: Any) -> Goal:
    data: dict[str, Any] = {
        "prompt": "请写一份关于太阳能优势的简报",
        "title": "太阳能简报",
        "constraints": ["使用中文"],
        "acceptance_criteria": ["至少列出三点优势", "包含明确结论"],
    }
    data.update(overrides)
    return Goal(**data)


def _task(goal: Goal, **overrides: Any) -> Task:
    data: dict[str, Any] = {
        "id": "tsk_demo",
        "goal_id": goal.id,
        "plan_key": "T1",
        "title": "调研优势",
        "description": "整理太阳能的至少三点优势",
        "acceptance_criteria": ["至少列出三点优势"],
        "status": TaskStatus.COMPLETED,
    }
    data.update(overrides)
    return Task(**data)


def _artifact(goal: Goal, task: Task, **overrides: Any) -> Artifact:
    data: dict[str, Any] = {
        "id": "art_demo",
        "goal_id": goal.id,
        "task_id": task.id,
        "run_id": "run_demo",
        "kind": ArtifactKind.TASK_OUTPUT,
        "title": "调研成果",
        "content": "1. 清洁\n2. 可再生\n3. 降低电费\n结论：太阳能值得推广。",
        "status": ArtifactStatus.ACCEPTED,
    }
    data.update(overrides)
    return Artifact(**data)


def _plan_text(plan: dict[str, Any], *, fenced: bool = False) -> str:
    text = json.dumps(plan, ensure_ascii=False)
    return f"```json\n{text}\n```" if fenced else text


def _roles(request: LLMRequest) -> list[MessageRole]:
    return [message.role for message in request.messages]


# ------------------------------------------------------------------ planning
async def test_plan_success_and_request_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    queen, provider, ledger = _make_queen(
        monkeypatch,
        [_response(_plan_text(VALID_PLAN), model="deepseek-v4-pro")],
        ANT_QUEEN_MODEL="deepseek-v4-pro",
        ANT_QUEEN_THINKING="true",
        ANT_QUEEN_REASONING_EFFORT="high",
        ANT_QUEEN_MAX_TOKENS="4096",
        ANT_MAX_TASKS="6",
    )
    goal = _goal()

    draft = await queen.plan(goal, available_tools=["word_count"])

    assert [task.key for task in draft.tasks] == ["T1", "T2"]
    assert draft.topological_order() == ["T1", "T2"]

    assert len(provider.requests) == 1
    request = provider.requests[0]
    assert request.model == "deepseek-v4-pro"
    assert request.max_tokens == 4096
    assert request.response_format is ResponseFormat.JSON_OBJECT
    assert request.thinking is True
    assert request.reasoning_effort == "high"
    assert _roles(request) == [MessageRole.SYSTEM, MessageRole.USER]
    system = request.messages[0].content or ""
    user = request.messages[1].content or ""
    assert "json" in system.lower()
    assert "tasks" in system and "acceptance_criteria" in system
    assert "word_count" not in system and "word_count" in user
    assert "最大任务数：6" in user
    assert "太阳能简报" in user
    assert "至少列出三点优势" in user
    assert "使用中文" in user

    assert len(ledger.records) == 1
    record = ledger.records[0]
    assert record.purpose is LLMPurpose.QUEEN_PLAN
    assert record.task_id is None and record.run_id is None
    assert record.provider == "deepseek"
    assert record.model == "deepseek-v4-pro"


async def test_plan_multiple_repairs_for_tools_and_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unknown_tool_plan = copy.deepcopy(VALID_PLAN)
    unknown_tool_plan["tasks"][1]["requested_tools"] = ["net_search"]
    missing_fields_plan = {
        "summary": "坏计划",
        "tasks": [{"key": "T1", "title": "缺少字段", "description": "缺少验收标准"}],
    }
    queen, provider, ledger = _make_queen(
        monkeypatch,
        [
            _response(json.dumps(unknown_tool_plan, ensure_ascii=False)),
            _response(json.dumps(missing_fields_plan, ensure_ascii=False)),
            _response(_plan_text(VALID_PLAN)),
        ],
        ANT_PLAN_REPAIR_ATTEMPTS="2",
    )

    draft = await queen.plan(_goal(), available_tools=())

    assert [task.key for task in draft.tasks] == ["T1", "T2"]
    assert len(provider.requests) == 3
    assert [record.purpose for record in ledger.records] == [
        LLMPurpose.QUEEN_PLAN,
        LLMPurpose.QUEEN_PLAN_REPAIR,
        LLMPurpose.QUEEN_PLAN_REPAIR,
    ]

    second = provider.requests[1]
    assert _roles(second) == [
        MessageRole.SYSTEM,
        MessageRole.USER,
        MessageRole.ASSISTANT,
        MessageRole.USER,
    ]
    assert second.messages[2].content == json.dumps(unknown_tool_plan, ensure_ascii=False)
    repair_one = second.messages[3].content or ""
    assert "net_search" in repair_one
    assert "未提供的工具" in repair_one
    assert "json" in repair_one.lower()

    third = provider.requests[2]
    assert _roles(third) == [
        MessageRole.SYSTEM,
        MessageRole.USER,
        MessageRole.ASSISTANT,
        MessageRole.USER,
        MessageRole.ASSISTANT,
        MessageRole.USER,
    ]
    assert third.messages[4].content == json.dumps(missing_fields_plan, ensure_ascii=False)
    repair_two = third.messages[5].content or ""
    assert "acceptance_criteria" in repair_two
    assert "上一条回复没有通过" in repair_two


async def test_plan_repairs_task_limit_and_accepts_fenced_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    single_task_plan = {
        "summary": "只做一个任务",
        "tasks": [copy.deepcopy(VALID_PLAN["tasks"][0])],
    }
    queen, provider, ledger = _make_queen(
        monkeypatch,
        [
            _response(_plan_text(VALID_PLAN, fenced=True)),
            _response(_plan_text(single_task_plan, fenced=True)),
        ],
        ANT_MAX_TASKS="1",
        ANT_PLAN_REPAIR_ATTEMPTS="1",
    )

    draft = await queen.plan(_goal())

    assert [task.key for task in draft.tasks] == ["T1"]
    assert len(provider.requests) == 2
    second = provider.requests[1]
    assert _roles(second) == [
        MessageRole.SYSTEM,
        MessageRole.USER,
        MessageRole.ASSISTANT,
        MessageRole.USER,
    ]
    repair = second.messages[3].content or ""
    assert "超过上限 1" in repair
    assert "任务数量仍须为 1 到 1" in repair
    assert [record.purpose for record in ledger.records] == [
        LLMPurpose.QUEEN_PLAN,
        LLMPurpose.QUEEN_PLAN_REPAIR,
    ]


async def test_plan_repair_exhaustion_and_empty_previous_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queen, provider, ledger = _make_queen(
        monkeypatch,
        [
            _response("   "),
            _response('{"summary": "空计划", "tasks": []}'),
        ],
        ANT_PLAN_REPAIR_ATTEMPTS="1",
    )

    with pytest.raises(PlanValidationError) as excinfo:
        await queen.plan(_goal())

    error = excinfo.value
    assert error.details["attempts"] == 2
    assert error.details["errors"]
    assert "2 次尝试" in str(error)
    assert len(provider.requests) == 2
    second = provider.requests[1]
    # An empty previous response must not be echoed back as an empty assistant message.
    assert _roles(second) == [
        MessageRole.SYSTEM,
        MessageRole.USER,
        MessageRole.USER,
    ]
    repair = second.messages[-1].content or ""
    assert "空内容" in repair
    assert [record.purpose for record in ledger.records] == [
        LLMPurpose.QUEEN_PLAN,
        LLMPurpose.QUEEN_PLAN_REPAIR,
    ]


# ------------------------------------------------------------------ review
async def test_review_success_and_request_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    verdict = {"approved": True, "score": 92, "issues": [], "feedback": "已覆盖全部验收标准"}
    queen, provider, ledger = _make_queen(
        monkeypatch, [_response(json.dumps(verdict, ensure_ascii=False), model="deepseek-flash")]
    )
    goal = _goal()
    task = _task(goal)
    artifact = _artifact(goal, task)

    result = await queen.review(goal, task, artifact, upstream_context="上游结论：成本下降")

    assert result.approved is True
    assert result.score == 92
    assert result.verdict is ValidationVerdict.APPROVED
    assert len(provider.requests) == 1
    request = provider.requests[0]
    assert request.model == "deepseek-flash"
    assert request.max_tokens == 4096
    assert request.response_format is ResponseFormat.JSON_OBJECT
    assert request.thinking is False
    assert request.reasoning_effort is None
    assert _roles(request) == [MessageRole.SYSTEM, MessageRole.USER]
    system = request.messages[0].content or ""
    user = request.messages[1].content or ""
    assert "json" in system.lower()
    assert "approved" in system
    assert artifact.content in user
    assert "至少列出三点优势" in user
    assert "上游结论：成本下降" in user
    assert "<artifact>" in user

    assert len(ledger.records) == 1
    record = ledger.records[0]
    assert record.purpose is LLMPurpose.QUEEN_REVIEW
    assert record.task_id == task.id
    assert record.run_id == "run_demo"
    assert record.model == "deepseek-flash"


async def test_review_final_checks_merged_deliverable(monkeypatch: pytest.MonkeyPatch) -> None:
    verdict = {"approved": False, "score": 55, "issues": [{"code": "missing_section", "message": "缺少成本说明"}], "feedback": "请补全成本说明"}
    queen, provider, ledger = _make_queen(
        monkeypatch, [_response(json.dumps(verdict, ensure_ascii=False), model="deepseek-flash")]
    )
    goal = _goal()

    result = await queen.review_final(goal, "# 最终合并稿\n\n已整理内容")

    assert result.approved is False
    assert len(provider.requests) == 1
    request = provider.requests[0]
    assert request.response_format is ResponseFormat.JSON_OBJECT
    assert "最终合并稿" in (request.messages[1].content or "")
    assert "最终交付物审核" in (request.messages[1].content or "")
    assert ledger.records[0].purpose is LLMPurpose.QUEEN_REVIEW
    assert ledger.records[0].task_id is None


async def test_review_repairs_invalid_structure(monkeypatch: pytest.MonkeyPatch) -> None:
    invalid_verdict = '{"approved": false, "score": 40}'
    valid_verdict = {
        "approved": False,
        "score": 40,
        "issues": [{"code": "missing_requirement", "message": "只列出了两点优势"}],
        "feedback": "请补充第三点优势后重新提交。",
    }
    queen, provider, ledger = _make_queen(
        monkeypatch,
        [
            _response(invalid_verdict, model="deepseek-flash"),
            _response(json.dumps(valid_verdict, ensure_ascii=False), model="deepseek-flash"),
        ],
        ANT_PLAN_REPAIR_ATTEMPTS="1",
    )
    goal = _goal()
    task = _task(goal)

    result = await queen.review(goal, task, _artifact(goal, task))

    assert result.approved is False
    assert result.verdict is ValidationVerdict.REVISE
    assert result.feedback.startswith("请补充第三点")
    assert len(result.issues) == 1
    assert len(provider.requests) == 2
    second = provider.requests[1]
    assert _roles(second) == [
        MessageRole.SYSTEM,
        MessageRole.USER,
        MessageRole.ASSISTANT,
        MessageRole.USER,
    ]
    assert second.messages[2].content == invalid_verdict
    repair = second.messages[3].content or ""
    assert "issues 或 feedback" in repair
    assert "json" in repair.lower()
    assert [record.purpose for record in ledger.records] == [
        LLMPurpose.QUEEN_REVIEW,
        LLMPurpose.QUEEN_REVIEW,
    ]


async def test_review_exhaustion_and_input_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queen, provider, _ = _make_queen(
        monkeypatch,
        [
            _response("not json", model="deepseek-flash"),
            _response('{"approved": true, "score": 200}', model="deepseek-flash"),
        ],
        ANT_PLAN_REPAIR_ATTEMPTS="1",
    )
    goal = _goal()
    task = _task(goal)

    with pytest.raises(OutputParseError) as excinfo:
        await queen.review(goal, task, _artifact(goal, task))
    assert excinfo.value.details["attempts"] == 2
    assert excinfo.value.details["errors"]
    assert len(provider.requests) == 2

    other_goal = _goal(title="别的目标")
    with pytest.raises(ValueError, match="task 不属于该目标"):
        await queen.review(other_goal, task, _artifact(goal, task))
    other_task = _task(goal, id="tsk_other", plan_key="T9")
    with pytest.raises(ValueError, match="artifact 不属于该任务"):
        await queen.review(goal, other_task, _artifact(goal, task))
    assert len(provider.requests) == 2


# ------------------------------------------------------------------ synthesis
async def test_synthesis_success_and_request_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    queen, provider, ledger = _make_queen(
        monkeypatch,
        [_response("  # 太阳能简报\n\n最终整合内容  ", model="deepseek-v4-pro")],
        ANT_QUEEN_MODEL="deepseek-v4-pro",
        ANT_QUEEN_THINKING="false",
        ANT_QUEEN_REASONING_EFFORT="none",
        ANT_QUEEN_MAX_TOKENS="2048",
    )
    goal = _goal()
    task_one = _task(goal)
    task_two = _task(
        goal,
        id="tsk_demo2",
        plan_key="T2",
        title="形成结论",
        description="基于 T1 写出结论",
        acceptance_criteria=["包含明确结论"],
        depends_on=[task_one.id],
    )
    artifact_one = _artifact(goal, task_one)
    artifact_two = _artifact(
        goal,
        task_two,
        id="art_demo2",
        run_id="run_demo2",
        title="结论成果",
        content="结论：太阳能值得推广。",
    )

    content = await queen.synthesize(goal, [task_one, task_two], [artifact_one, artifact_two])

    assert content == "# 太阳能简报\n\n最终整合内容"
    assert len(provider.requests) == 1
    request = provider.requests[0]
    assert request.model == "deepseek-v4-pro"
    assert request.max_tokens == 2048
    assert request.response_format is ResponseFormat.TEXT
    assert request.thinking is False
    assert request.reasoning_effort is None
    assert _roles(request) == [MessageRole.SYSTEM, MessageRole.USER]
    system = request.messages[0].content or ""
    user = request.messages[1].content or ""
    assert "Markdown" in system
    assert "任务 T1：调研优势" in user
    assert "任务 T2：形成结论" in user
    assert artifact_one.content in user
    assert artifact_two.content in user
    assert "至少列出三点优势" in user
    assert "包含明确结论" in user
    assert "art_demo" in user and "art_demo2" in user
    assert ledger.records[0].purpose is LLMPurpose.QUEEN_SYNTHESIZE
    assert ledger.records[0].task_id is None


async def test_synthesis_uses_independent_thinking_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queen, provider, _ = _make_queen(
        monkeypatch,
        [_response("最终整合内容", model="deepseek-v4-pro")],
        ANT_QUEEN_THINKING="true",
        ANT_QUEEN_REASONING_EFFORT="high",
    )
    goal = _goal()
    task = _task(goal)
    artifact = _artifact(goal, task)

    await queen.synthesize(goal, [task], [artifact])

    request = provider.requests[0]
    assert request.thinking is False
    assert request.reasoning_effort is None


async def test_synthesis_validation_and_truncated_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    goal = _goal()
    task = _task(goal)
    draft = _artifact(goal, task, status=ArtifactStatus.DRAFT)
    accepted = _artifact(goal, task)

    queen, provider, _ = _make_queen(monkeypatch, [])
    with pytest.raises(ValueError, match="至少需要一个已验收工件"):
        await queen.synthesize(goal, [task], [])
    with pytest.raises(ValueError, match="已验收 task_output"):
        await queen.synthesize(goal, [task], [draft])
    with pytest.raises(ValueError, match="找不到工件"):
        await queen.synthesize(goal, [], [accepted])
    assert provider.requests == []

    truncated_queen, truncated_provider, _ = _make_queen(
        monkeypatch,
        [_response("# 开头部分", finish_reason=FinishReason.LENGTH)],
    )
    with pytest.raises(OutputParseError, match="截断"):
        await truncated_queen.synthesize(goal, [task], [accepted])
    assert len(truncated_provider.requests) == 1

    empty_queen, _, _ = _make_queen(monkeypatch, [_response("   ")])
    with pytest.raises(OutputParseError, match="空内容"):
        await empty_queen.synthesize(goal, [task], [accepted])


async def test_direct_answer_uses_one_minimal_text_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queen, provider, ledger = _make_queen(
        monkeypatch,
        [_response("太阳能清洁且可再生。", model="deepseek-v4-pro")],
    )
    goal = _goal()

    content = await queen.answer_direct(goal)

    assert content == "太阳能清洁且可再生。"
    assert len(provider.requests) == 1
    request = provider.requests[0]
    assert request.model == "deepseek-v4-pro"
    assert request.response_format is ResponseFormat.TEXT
    assert request.thinking is False
    assert request.reasoning_effort is None
    assert request.max_tokens == 2048
    assert _roles(request) == [MessageRole.SYSTEM, MessageRole.USER]
    assert "直接" in (request.messages[0].content or "")
    assert goal.prompt in (request.messages[1].content or "")
    assert ledger.records[0].purpose is LLMPurpose.QUEEN_SYNTHESIZE
