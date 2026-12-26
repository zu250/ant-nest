"""DeepSeek pricing table loading, peak/off-peak detection and cost calculation.

Prices follow ``config/pricing.json`` (verified 2026-12-20 against the official
DeepSeek pricing page): USD per 1M tokens with separate peak/off-peak prices
for cache-hit input, cache-miss input and output. Peak windows are defined in
UTC on configured weekdays, excluding configured Chinese public holidays only
for years whose holiday calendar is declared complete; incomplete years are
priced conservatively as peak on workdays.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, ValidationError, field_validator, model_validator

from ant_nest.errors import ConfigError
from ant_nest.schemas import CostBreakdown, TokenUsage
from ant_nest.schemas.common import AntModel

USD_QUANTUM = Decimal("0.00000001")
_HHMM_PATTERN = r"^(?:[01]\d|2[0-3]):[0-5]\d$"


def quantize_usd(value: Decimal, *, rounding: str = ROUND_HALF_UP) -> Decimal:
    """Quantize a USD amount to 8 decimal places."""
    return value.quantize(USD_QUANTUM, rounding=rounding)


def _format_validation_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for error in exc.errors()[:8]:
        location = ".".join(str(part) for part in error.get("loc", ())) or "<root>"
        parts.append(f"{location}: {error.get('msg', 'invalid')}")
    return "; ".join(parts) or "invalid pricing config"


class PricePair(AntModel):
    peak: Decimal = Field(ge=0)
    off_peak: Decimal = Field(ge=0)


class ModelPrice(AntModel):
    input_cache_hit: PricePair
    input_cache_miss: PricePair
    output: PricePair


class PeakWindow(AntModel):
    start: str = Field(pattern=_HHMM_PATTERN)
    end: str = Field(pattern=_HHMM_PATTERN)

    @model_validator(mode="after")
    def _not_equal(self) -> "PeakWindow":
        if self.start == self.end:
            raise ValueError("peak 窗口的 start 与 end 不能相同")
        return self


class LocalComputePrice(AntModel):
    usd_per_hour: Decimal = Field(default=Decimal("0"), ge=0)
    notes: str = Field(default="", max_length=2000)


class PricingConfig(AntModel):
    schema_version: Literal[1]
    effective_date: date
    currency: Literal["USD"] = "USD"
    price_unit_tokens: int = Field(gt=0)
    source: str = Field(default="", max_length=2000)
    notes: str = Field(default="", max_length=4000)
    peak_windows_utc: list[PeakWindow] = Field(default_factory=list, max_length=16)
    peak_weekdays: list[int] = Field(default_factory=list, max_length=7)
    holiday_calendar_complete_years: list[int] = Field(default_factory=list, max_length=50)
    holiday_dates: list[date] = Field(default_factory=list, max_length=1000)
    models: dict[str, ModelPrice] = Field(min_length=1)
    local_compute: LocalComputePrice = Field(default_factory=LocalComputePrice)

    @field_validator("peak_weekdays")
    @classmethod
    def _valid_weekdays(cls, values: list[int]) -> list[int]:
        if any(value < 0 or value > 6 for value in values):
            raise ValueError("peak_weekdays 必须是 0-6（周一=0）")
        return sorted(set(values))

    @field_validator("holiday_calendar_complete_years")
    @classmethod
    def _valid_years(cls, values: list[int]) -> list[int]:
        if any(value < 2000 or value > 2100 for value in values):
            raise ValueError("holiday_calendar_complete_years 必须在 2000-2100 之间")
        return sorted(set(values))

    @field_validator("holiday_dates")
    @classmethod
    def _unique_dates(cls, values: list[date]) -> list[date]:
        return sorted(set(values))


def _minutes(hhmm: str) -> int:
    hours, minutes = hhmm.split(":")
    return int(hours) * 60 + int(minutes)


class PricingTable:
    """Validated pricing configuration plus tariff and cost calculations."""

    def __init__(self, config: PricingConfig) -> None:
        self._config = config
        self._windows = [(_minutes(w.start), _minutes(w.end)) for w in config.peak_windows_utc]
        self._weekdays = set(config.peak_weekdays)
        self._complete_years = set(config.holiday_calendar_complete_years)
        self._holidays = set(config.holiday_dates)

    @property
    def config(self) -> PricingConfig:
        return self._config

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PricingTable":
        try:
            config = PricingConfig.model_validate(data)
        except ValidationError as exc:
            raise ConfigError(
                f"定价配置不合法：{_format_validation_error(exc)}"
            ) from exc
        return cls(config)

    @classmethod
    def from_file(cls, path: str | Path) -> "PricingTable":
        file_path = Path(path)
        try:
            raw = file_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"无法读取定价文件 {file_path}: {exc}") from exc
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"定价文件不是合法 JSON（{file_path}）：{exc}") from exc
        if not isinstance(data, dict):
            raise ConfigError(f"定价文件顶层必须是 JSON 对象：{file_path}")
        try:
            return cls.from_dict(data)
        except ConfigError as exc:
            raise ConfigError(f"{exc}（文件：{file_path}）") from exc

    def is_peak(self, moment: datetime) -> bool:
        """Return whether ``moment`` falls in a configured UTC peak window."""
        if moment.tzinfo is None:
            raise ValueError("moment 必须携带时区信息")
        utc = moment.astimezone(timezone.utc)
        if utc.weekday() not in self._weekdays:
            return False
        day = utc.date()
        if day.year in self._complete_years and day in self._holidays:
            return False
        minute_of_day = utc.hour * 60 + utc.minute
        for start, end in self._windows:
            if start < end:
                if start <= minute_of_day < end:
                    return True
            elif minute_of_day >= start or minute_of_day < end:
                return True
        return False

    def model_price(self, model: str) -> ModelPrice:
        price = self._config.models.get(model)
        if price is None:
            raise ConfigError(f"定价配置缺少模型 {model!r} 的价格")
        return price

    def tariff_prices(self, model: str, moment: datetime) -> tuple[str, dict[str, Decimal]]:
        price = self.model_price(model)
        tariff = "peak" if self.is_peak(moment) else "off_peak"
        return tariff, {
            "input_cache_hit": getattr(price.input_cache_hit, tariff),
            "input_cache_miss": getattr(price.input_cache_miss, tariff),
            "output": getattr(price.output, tariff),
        }

    def max_unit_prices(self, model: str) -> tuple[Decimal, Decimal]:
        """Worst-case (cache-miss input, output) unit prices for reservations."""
        price = self.model_price(model)
        miss = max(price.input_cache_miss.peak, price.input_cache_miss.off_peak)
        output = max(price.output.peak, price.output.off_peak)
        return miss, output

    def cost_for(
        self,
        *,
        provider: str,
        model: str,
        usage: TokenUsage,
        started_at: datetime,
        duration_ms: int | None = None,
    ) -> tuple[CostBreakdown, dict[str, Any]]:
        """Compute an actual call cost and a JSON-safe price snapshot.

        Cloud calls use the tariff (peak/off-peak) at ``started_at``. Local
        Ollama calls charge no API cost; optional local compute cost uses the
        configured hourly rate multiplied by ``duration_ms``.
        """
        if provider == "ollama":
            return self._local_cost(model=model, duration_ms=duration_ms or 0)
        tariff, unit = self.tariff_prices(model, started_at)
        denominator = Decimal(self._config.price_unit_tokens)
        api_cost = (
            Decimal(usage.cached_input_tokens) * unit["input_cache_hit"]
            + Decimal(usage.uncached_input_tokens) * unit["input_cache_miss"]
            + Decimal(usage.output_tokens) * unit["output"]
        ) / denominator
        snapshot: dict[str, Any] = {
            "kind": "api",
            "schema_version": self._config.schema_version,
            "effective_date": self._config.effective_date.isoformat(),
            "currency": self._config.currency,
            "price_unit_tokens": self._config.price_unit_tokens,
            "model": model,
            "tariff": tariff,
            "unit_prices": {key: str(value) for key, value in unit.items()},
            "tokens": {
                "input": usage.input_tokens,
                "cached_input": usage.cached_input_tokens,
                "uncached_input": usage.uncached_input_tokens,
                "output": usage.output_tokens,
            },
        }
        return CostBreakdown(api_cost_usd=quantize_usd(api_cost)), snapshot

    def _local_cost(
        self, *, model: str, duration_ms: int
    ) -> tuple[CostBreakdown, dict[str, Any]]:
        rate = self._config.local_compute.usd_per_hour
        millis = max(0, int(duration_ms))
        compute_cost = rate * Decimal(millis) / Decimal(3_600_000)
        snapshot: dict[str, Any] = {
            "kind": "local_compute",
            "currency": self._config.currency,
            "provider": "ollama",
            "model": model,
            "usd_per_hour": str(rate),
            "duration_ms": millis,
        }
        return CostBreakdown(compute_cost_usd=quantize_usd(compute_cost)), snapshot


__all__ = [
    "USD_QUANTUM",
    "PricePair",
    "ModelPrice",
    "PeakWindow",
    "LocalComputePrice",
    "PricingConfig",
    "PricingTable",
    "quantize_usd",
]
