"""Token, cost, budget and LLM-call ledger schemas."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Literal

from pydantic import Field, computed_field, model_validator

from ant_nest.schemas.common import (
    AntModel,
    FeedbackText,
    Identifier,
    NameText,
    Timestamp,
    new_llm_call_id,
    utc_now,
)
from ant_nest.schemas.enums import LLMCallStatus, LLMPurpose


class TokenUsage(AntModel):
    """Normalised token counts returned by a provider."""

    input_tokens: int = Field(default=0, ge=0)
    cached_input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _cached_within_input(self) -> "TokenUsage":
        if self.cached_input_tokens > self.input_tokens:
            raise ValueError("cached_input_tokens 不能大于 input_tokens")
        return self

    @property
    def uncached_input_tokens(self) -> int:
        return self.input_tokens - self.cached_input_tokens

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class CostBreakdown(AntModel):
    """API cost and optional local-compute cost, both in USD."""

    api_cost_usd: Decimal = Field(default=Decimal("0"), ge=0)
    compute_cost_usd: Decimal = Field(default=Decimal("0"), ge=0)
    currency: Literal["USD"] = "USD"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_cost_usd(self) -> Decimal:
        return self.api_cost_usd + self.compute_cost_usd


class BudgetState(AntModel):
    """A goal's budget and current usage snapshot.

    ``budget_usd == 0`` and ``token_budget == 0`` mean "no cap". ``remaining_*``
    subtract both spent and reserved amounts and never go below zero. ``None``
    means the corresponding budget is unlimited.
    """

    goal_id: Identifier
    budget_usd: Decimal = Field(default=Decimal("0"), ge=0)
    token_budget: int = Field(default=0, ge=0)
    spent_usd: Decimal = Field(default=Decimal("0"), ge=0)
    reserved_usd: Decimal = Field(default=Decimal("0"), ge=0)
    spent_tokens: int = Field(default=0, ge=0)
    reserved_tokens: int = Field(default=0, ge=0)
    api_call_budget: int = Field(default=0, ge=0)
    api_calls_used: int = Field(default=0, ge=0)

    @property
    def usd_unlimited(self) -> bool:
        return self.budget_usd == 0

    @property
    def tokens_unlimited(self) -> bool:
        return self.token_budget == 0

    @property
    def remaining_usd(self) -> Decimal | None:
        if self.usd_unlimited:
            return None
        return max(
            Decimal("0"), self.budget_usd - self.spent_usd - self.reserved_usd
        )

    @property
    def remaining_tokens(self) -> int | None:
        if self.tokens_unlimited:
            return None
        return max(0, self.token_budget - self.spent_tokens - self.reserved_tokens)


class LLMCallRecord(AntModel):
    """One logical model call for the usage/cost ledger (success or failure)."""

    id: Identifier = Field(default_factory=new_llm_call_id)
    goal_id: Identifier
    task_id: Identifier | None = None
    run_id: Identifier | None = None
    purpose: LLMPurpose
    status: LLMCallStatus = LLMCallStatus.SUCCEEDED
    provider: NameText
    model: NameText

    usage: TokenUsage = Field(default_factory=TokenUsage)
    cost: CostBreakdown = Field(default_factory=CostBreakdown)
    price_snapshot: dict[str, Any] | None = None
    raw_usage: dict[str, Any] | None = None

    request_id: str | None = Field(default=None, max_length=128)
    # 1 = first provider attempt; >1 = gateway retry attempt.
    attempt_no: int = Field(default=1, ge=1)
    started_at: Timestamp = Field(default_factory=utc_now)
    finished_at: Timestamp | None = None
    duration_ms: int | None = Field(default=None, ge=0)
    error_code: NameText | None = None
    error_message: FeedbackText | None = None

    @model_validator(mode="after")
    def _check_consistency(self) -> "LLMCallRecord":
        if self.run_id is not None and self.task_id is None:
            raise ValueError("设置 run_id 时必须同时设置 task_id")
        if self.finished_at is not None and self.finished_at < self.started_at:
            raise ValueError("finished_at 不能早于 started_at")
        if (
            self.status is LLMCallStatus.FAILED
            and not self.error_code
            and not self.error_message
        ):
            raise ValueError("失败的模型调用必须包含 error_code 或 error_message")
        return self
