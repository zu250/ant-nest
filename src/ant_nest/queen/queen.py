"""The Queen: goal planning, result review and final synthesis.

All model calls go through :class:`ant_nest.providers.gateway.LLMGateway`, so
retries, ledger writes and future budget metering apply uniformly. Structured
outputs are validated with Pydantic; invalid output triggers a bounded repair
loop controlled by ``Settings.plan_repair_attempts`` before a domain error is
raised.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any, Literal, TypeVar

from pydantic import ValidationError

from ant_nest.config import ReasoningEffort, Settings
from ant_nest.errors import (
    AntNestError,
    BudgetExceededError,
    OutputParseError,
    PlanValidationError,
)
from ant_nest.providers.base import (
    ChatMessage,
    DeltaCallback,
    FinishReason,
    LLMRequest,
    MessageRole,
    ResponseFormat,
)
from ant_nest.providers.gateway import GatewayContext, LLMGateway
from ant_nest.queen import prompts
from ant_nest.schemas import (
    Artifact,
    ArtifactKind,
    ArtifactStatus,
    ExecutionMode,
    Goal,
    LLMPurpose,
    PlanDraft,
    Task,
    ValidationResult,
    validate_plan_limits,
)

T = TypeVar("T")
_MAX_REPAIR_ECHO_CHARS = 4_000


class _StructuredOutputError(Exception):
    """Internal signal that all structured-output attempts were invalid."""

    def __init__(self, errors: list[str], *, attempts: int) -> None:
        super().__init__("structured output failed validation")
        self.errors = list(errors)
        self.attempts = attempts


def _parse_json_object(text: str) -> dict[str, Any]:
    """Parse a single JSON object, tolerating one surrounding markdown fence."""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    if not stripped:
        raise ValueError("模型返回空内容")
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"json 解析失败: {exc.msg}（第 {exc.lineno} 行，第 {exc.colno} 列）"
        ) from exc
    if not isinstance(parsed, dict):
        raise ValueError("json 顶层必须是对象")
    return parsed


def _format_exception_errors(exc: Exception) -> list[str]:
    """Convert validation/domain errors into concise, prompt-safe messages."""
    if isinstance(exc, ValidationError):
        formatted: list[str] = []
        for error in exc.errors()[:12]:
            location = ".".join(str(part) for part in error.get("loc", ())) or "<root>"
            formatted.append(f"{location}: {error.get('msg', 'invalid')}")
        return formatted or ["输出不符合 json 契约"]
    if isinstance(exc, AntNestError):
        return [exc.message or str(exc)]
    return [str(exc).strip() or type(exc).__name__]


class Queen:
    """DeepSeek-backed planner, reviewer and final synthesizer."""

    def __init__(self, gateway: LLMGateway, settings: Settings) -> None:
        self._gateway = gateway
        self._settings = settings

    # ------------------------------------------------------------------ public API
    async def plan(
        self, goal: Goal, *, available_tools: Sequence[str] = ()
    ) -> PlanDraft:
        """Generate a validated DAG plan for ``goal`` with bounded repair."""
        max_tasks = self._settings.max_tasks
        thinking = self._settings.queen_thinking
        reasoning_effort = self._settings.queen_reasoning_effort
        max_tokens = self._settings.queen_max_tokens
        if goal.execution_mode is ExecutionMode.BALANCED:
            max_tasks = min(max_tasks, self._settings.balanced_plan_max_tasks)
            thinking = self._settings.balanced_plan_thinking
            reasoning_effort = "none" if not thinking else reasoning_effort
            max_tokens = min(max_tokens, self._settings.balanced_plan_max_tokens)
        elif goal.execution_mode is ExecutionMode.DEEP:
            max_tasks = min(max_tasks, self._settings.deep_plan_max_tasks)
        system_text, user_text = prompts.build_plan_prompt(
            goal,
            max_tasks=max_tasks,
            available_tools=available_tools,
        )
        context = GatewayContext(goal_id=goal.id, purpose=LLMPurpose.QUEEN_PLAN)
        allowed_tools = {
            tool.strip() for tool in available_tools if tool.strip()
        }

        def parse(data: dict[str, Any]) -> PlanDraft:
            draft = PlanDraft.model_validate(data)
            validate_plan_limits(draft, max_tasks=max_tasks)
            requested = {
                tool for task in draft.tasks for tool in task.requested_tools
            }
            unknown = sorted(requested - allowed_tools)
            if unknown:
                raise PlanValidationError(
                    f"计划请求了未提供的工具: {', '.join(unknown)}",
                    details={"unknown_tools": unknown},
                )
            return draft

        try:
            return await self._complete_structured(
                initial_messages=[
                    ChatMessage(role=MessageRole.SYSTEM, content=system_text),
                    ChatMessage(role=MessageRole.USER, content=user_text),
                ],
                context=context,
                call_purpose=LLMPurpose.QUEEN_PLAN,
                repair_purpose=LLMPurpose.QUEEN_PLAN_REPAIR,
                model=self._settings.queen_model,
                max_tokens=max_tokens,
                thinking=thinking,
                reasoning_effort=reasoning_effort,
                parse=parse,
                build_repair_prompt=lambda errors: prompts.build_plan_repair_prompt(
                    errors, max_tasks=max_tasks
                ),
            )
        except _StructuredOutputError as exc:
            raise PlanValidationError(
                f"蚁后生成的计划在 {exc.attempts} 次尝试后仍未通过校验",
                details={"errors": exc.errors, "attempts": exc.attempts},
            ) from exc

    async def review(
        self,
        goal: Goal,
        task: Task,
        artifact: Artifact,
        *,
        upstream_context: str = "",
    ) -> ValidationResult:
        """Independently review a task artifact against task/goal criteria."""
        if task.goal_id != goal.id:
            raise ValueError("task 不属于该目标")
        if (
            artifact.goal_id != goal.id
            or artifact.task_id != task.id
            or artifact.kind is not ArtifactKind.TASK_OUTPUT
        ):
            raise ValueError("artifact 不属于该任务或不是 task_output 工件")

        system_text, user_text = prompts.build_review_prompt(
            goal, task, artifact, upstream_context=upstream_context,
            max_artifact_chars=self._settings.review_max_artifact_chars,
            max_upstream_chars=self._settings.review_max_upstream_chars,
        )
        context = GatewayContext(
            goal_id=goal.id,
            purpose=LLMPurpose.QUEEN_REVIEW,
            task_id=task.id,
            run_id=artifact.run_id,
        )

        def parse(data: dict[str, Any]) -> ValidationResult:
            return ValidationResult.model_validate(data)

        try:
            return await self._complete_structured(
                initial_messages=[
                    ChatMessage(role=MessageRole.SYSTEM, content=system_text),
                    ChatMessage(role=MessageRole.USER, content=user_text),
                ],
                context=context,
                call_purpose=LLMPurpose.QUEEN_REVIEW,
                repair_purpose=LLMPurpose.QUEEN_REVIEW,
                model=self._settings.verifier_model,
                max_tokens=self._settings.verifier_max_tokens,
                thinking=self._settings.verifier_thinking,
                reasoning_effort=self._settings.verifier_reasoning_effort,
                parse=parse,
                build_repair_prompt=prompts.build_review_repair_prompt,
            )
        except _StructuredOutputError as exc:
            raise OutputParseError(
                f"蚁后审查输出在 {exc.attempts} 次尝试后仍不符合契约",
                details={"errors": exc.errors, "attempts": exc.attempts},
            ) from exc

    async def review_final(self, goal: Goal, content: str) -> ValidationResult:
        """Critical final check after Python merged a multi-task deliverable."""
        task = Task(
            goal_id=goal.id,
            title="最终交付物审核",
            description="检查最终合并成果是否完整覆盖用户目标，无关键遗漏、事实冲突或重复内容。",
            acceptance_criteria=goal.acceptance_criteria or [
                "覆盖全部用户要求，事实准确、结构清晰、无关键遗漏"
            ],
            complexity=5,
        )
        artifact = Artifact(
            goal_id=goal.id, task_id=task.id, run_id="final_review",
            kind=ArtifactKind.TASK_OUTPUT, title="最终交付物",
            content=content, status=ArtifactStatus.DRAFT,
        )
        system_text, user_text = prompts.build_review_prompt(
            goal, task, artifact,
            max_artifact_chars=self._settings.review_max_artifact_chars,
            max_upstream_chars=self._settings.review_max_upstream_chars,
        )
        context = GatewayContext(goal_id=goal.id, purpose=LLMPurpose.QUEEN_REVIEW)
        try:
            return await self._complete_structured(
                initial_messages=[
                    ChatMessage(role=MessageRole.SYSTEM, content=system_text),
                    ChatMessage(role=MessageRole.USER, content=user_text),
                ],
                context=context,
                call_purpose=LLMPurpose.QUEEN_REVIEW,
                repair_purpose=LLMPurpose.QUEEN_REVIEW,
                model=self._settings.verifier_model,
                max_tokens=self._settings.verifier_max_tokens,
                thinking=self._settings.verifier_thinking,
                reasoning_effort=self._settings.verifier_reasoning_effort,
                parse=ValidationResult.model_validate,
                build_repair_prompt=prompts.build_review_repair_prompt,
            )
        except _StructuredOutputError as exc:
            raise OutputParseError(
                f"最终交付物审核输出在 {exc.attempts} 次尝试后仍不符合契约",
                details={"errors": exc.errors, "attempts": exc.attempts},
            ) from exc

    async def synthesize(
        self,
        goal: Goal,
        tasks: Sequence[Task],
        artifacts: Sequence[Artifact],
        *,
        on_delta: DeltaCallback | None = None,
    ) -> str:
        """Combine accepted task artifacts into the final Markdown deliverable."""
        if not artifacts:
            raise ValueError("至少需要一个已验收工件")
        task_by_id = {task.id: task for task in tasks}
        for artifact in artifacts:
            if (
                artifact.goal_id != goal.id
                or artifact.kind is not ArtifactKind.TASK_OUTPUT
                or artifact.status is not ArtifactStatus.ACCEPTED
            ):
                raise ValueError(
                    "synthesize 只接受属于该目标的已验收 task_output 工件"
                )
            task = task_by_id.get(artifact.task_id or "")
            if task is None or task.goal_id != goal.id:
                raise ValueError(f"找不到工件 {artifact.id} 对应的目标任务")

        system_text, user_text = prompts.build_synthesis_prompt(
            goal, tasks, artifacts,
            max_total_chars=self._settings.synthesis_max_total_chars,
            per_artifact_chars=self._settings.synthesis_per_artifact_chars,
        )
        context = GatewayContext(
            goal_id=goal.id, purpose=LLMPurpose.QUEEN_SYNTHESIZE
        )
        request = self._build_request(
            model=self._settings.queen_model,
            messages=[
                ChatMessage(role=MessageRole.SYSTEM, content=system_text),
                ChatMessage(role=MessageRole.USER, content=user_text),
            ],
            max_tokens=self._settings.queen_max_tokens,
            thinking=self._settings.queen_synthesis_thinking,
            reasoning_effort=self._settings.queen_synthesis_reasoning_effort,
            response_format=ResponseFormat.TEXT,
        )
        response = await self._gateway.complete(
            request, context=context, on_delta=on_delta
        )
        if response.finish_reason is FinishReason.LENGTH:
            raise OutputParseError(
                "蚁后最终综合输出因达到长度上限被截断",
                details={"goal_id": goal.id},
            )
        content = response.content.strip()
        if not content:
            raise OutputParseError(
                "蚁后最终综合返回空内容", details={"goal_id": goal.id}
            )
        return content

    async def answer_direct(
        self, goal: Goal, *, on_delta: DeltaCallback | None = None
    ) -> str:
        """Answer a short, self-contained goal in a single Queen call.

        This is the simple-goal fast path: it skips planning, workers, review
        and synthesis. The engine only calls it after the conservative
        ``should_use_direct_fast_path`` check succeeds.
        """
        system_text, user_text = prompts.build_direct_answer_prompt(goal)
        request = self._build_request(
            model=self._settings.queen_model,
            messages=[
                ChatMessage(role=MessageRole.SYSTEM, content=system_text),
                ChatMessage(role=MessageRole.USER, content=user_text),
            ],
            max_tokens=self._settings.fast_path_max_tokens,
            thinking=self._settings.queen_synthesis_thinking,
            reasoning_effort=self._settings.queen_synthesis_reasoning_effort,
            response_format=ResponseFormat.TEXT,
        )
        # Keep the existing ledger purpose contract; the fast path is a final
        # answer without changing the database enum.
        context = GatewayContext(goal_id=goal.id, purpose=LLMPurpose.QUEEN_SYNTHESIZE)
        response = await self._gateway.complete(
            request, context=context, on_delta=on_delta
        )
        if response.finish_reason is FinishReason.LENGTH:
            raise OutputParseError(
                "蚁后快速回答因达到长度上限被截断",
                details={"goal_id": goal.id},
            )
        content = response.content.strip()
        if not content:
            raise OutputParseError(
                "蚁后快速回答返回空内容", details={"goal_id": goal.id}
            )
        return content

    # ------------------------------------------------------------------ internals
    def _build_request(
        self,
        *,
        model: str,
        messages: Sequence[ChatMessage],
        max_tokens: int,
        thinking: bool,
        reasoning_effort: ReasoningEffort,
        response_format: ResponseFormat,
    ) -> LLMRequest:
        effort: Literal["low", "high", "max"] | None = None
        if thinking and reasoning_effort != "none":
            effort = reasoning_effort
        return LLMRequest(
            model=model,
            messages=list(messages),
            max_tokens=max_tokens,
            response_format=response_format,
            thinking=thinking,
            reasoning_effort=effort,
        )

    async def _complete_structured(
        self,
        *,
        initial_messages: Sequence[ChatMessage],
        context: GatewayContext,
        call_purpose: LLMPurpose,
        repair_purpose: LLMPurpose,
        model: str,
        max_tokens: int,
        thinking: bool,
        reasoning_effort: ReasoningEffort,
        parse: Callable[[dict[str, Any]], T],
        build_repair_prompt: Callable[[Sequence[str]], str],
    ) -> T:
        messages = list(initial_messages)
        max_attempts = 1 + self._settings.plan_repair_attempts
        last_errors: list[str] = []

        for attempt_index in range(max_attempts):
            purpose = call_purpose if attempt_index == 0 else repair_purpose
            request = self._build_request(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                thinking=thinking,
                reasoning_effort=reasoning_effort,
                response_format=ResponseFormat.JSON_OBJECT,
            )
            response = await self._gateway.complete(
                request,
                context=context.model_copy(update={"purpose": purpose}),
            )
            try:
                data = _parse_json_object(response.content)
                return parse(data)
            except BudgetExceededError:
                raise
            except (ValidationError, ValueError, AntNestError) as exc:
                last_errors = _format_exception_errors(exc)

            if attempt_index + 1 >= max_attempts:
                break
            previous = response.content.strip()
            if previous:
                if len(previous) > _MAX_REPAIR_ECHO_CHARS:
                    previous = previous[:_MAX_REPAIR_ECHO_CHARS] + "\n...(已截断)"
                messages.append(
                    ChatMessage(role=MessageRole.ASSISTANT, content=previous)
                )
            messages.append(
                ChatMessage(
                    role=MessageRole.USER,
                    content=build_repair_prompt(last_errors),
                )
            )

        raise _StructuredOutputError(last_errors, attempts=max_attempts)


__all__ = ["Queen"]
