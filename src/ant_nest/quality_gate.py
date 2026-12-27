"""Deterministic Python checks used before any optional Queen review.

These checks cannot replace semantic judgement for every task, but they catch
the common failure modes cheaply: missing/empty output, refusal markers, JSON
and Python syntax errors, and wildly under-sized deliverables. The engine
uses them to skip cloud review for routine BALANCED/DEEP tasks while still
asking DeepSeek about code and high-complexity work.
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field

from ant_nest.config import Settings
from ant_nest.schemas import ExecutionMode, Goal, OutputFormat, Task, ValidationIssue

_REFUSAL_START = re.compile(
    r"^\s*(?:抱歉|对不起|我无法|无法完成|不能完成|无法提供|I\s+(?:cannot|can't|am unable)|TODO|待补充)",
    re.IGNORECASE,
)
_CODE_TERMS = ("python", "代码", "函数", "脚本", "程序", "code", "function", "script")
_BLOCK = re.compile(r"```(?:[a-zA-Z0-9_+-]+)?\s*\n(.*?)```", re.DOTALL)


@dataclass(slots=True)
class QualityAssessment:
    approved: bool
    score: int
    issues: list[ValidationIssue] = field(default_factory=list)
    feedback: str = ""
    needs_cloud_review: bool = False


def _issue(code: str, message: str) -> ValidationIssue:
    return ValidationIssue(code=code, message=message)


def _requires_code(task: Task) -> bool:
    text = f"{task.title}\n{task.description}\n{task.acceptance_criteria}".casefold()
    return any(term.casefold() in text for term in _CODE_TERMS)


def assess_worker_output(
    goal: Goal, task: Task, content: str, settings: Settings
) -> QualityAssessment:
    """Return a deterministic verdict and whether cloud review is warranted."""
    text = (content or "").strip()
    issues: list[ValidationIssue] = []
    if task.output_format is OutputFormat.JSON:
        try:
            json.loads(text)
        except json.JSONDecodeError as exc:
            issues.append(_issue("invalid_json", f"content 不是合法 JSON：{exc.msg}"))
    elif len(text) < (24 if task.complexity >= 2 else 8):
        issues.append(_issue("too_short", "成果正文过短，未形成可交付内容"))
    if _REFUSAL_START.search(text[:400]):
        issues.append(_issue("refusal_or_unfinished", "成果以拒答或未完成标记开头"))

    code_task = _requires_code(task) and task.output_format is not OutputFormat.JSON
    if code_task:
        blocks = _BLOCK.findall(text)
        if not blocks and "def " in text:
            # Local models sometimes return raw code without fences; accept a
            # parseable whole-body Python snippet rather than forcing a retry.
            blocks = [text]
        if not blocks:
            issues.append(_issue("missing_code_block", "代码任务未找到 fenced 代码块"))
        for block in blocks:
            if "def " in block or "class " in block or "import " in block:
                try:
                    ast.parse(block)
                except SyntaxError as exc:
                    issues.append(_issue(
                        "invalid_python_syntax",
                        f"代码块第 {exc.lineno or '?'} 行语法错误：{exc.msg or 'invalid syntax'}",
                    ))
                    break

    mode = goal.execution_mode
    threshold = (
        settings.deep_cloud_review_complexity
        if mode is ExecutionMode.DEEP
        else settings.balanced_cloud_review_complexity
    )
    needs_cloud = mode in {ExecutionMode.BALANCED, ExecutionMode.DEEP} and (
        code_task or task.complexity >= threshold
    )
    if issues:
        feedback = "；".join(issue.message for issue in issues)
        return QualityAssessment(
            approved=False,
            score=30,
            issues=issues,
            feedback=feedback[:4000],
            needs_cloud_review=False,
        )
    return QualityAssessment(
        approved=True,
        score=85,
        feedback="Python 确定性质量门通过",
        needs_cloud_review=bool(needs_cloud),
    )


__all__ = ["QualityAssessment", "assess_worker_output"]
