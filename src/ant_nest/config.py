"""Application configuration for ANT NEST.

Configuration is loaded from environment variables and an optional ``.env``
file. Most fields use the ``ANT_`` environment prefix (for example
``ANT_QUEEN_MODEL`` sets ``queen_model``). DeepSeek credentials/endpoint keep
their conventional names ``DEEPSEEK_API_KEY`` and ``DEEPSEEK_BASE_URL``.

Secrets are stored as ``SecretStr`` and are never included in ``repr``, JSON
dumps or the ``public_summary()`` helper used by the CLI.
"""

from __future__ import annotations

import re
from decimal import Decimal
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ant_nest.errors import ConfigError
from ant_nest.schemas.enums import ExecutionMode

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
RoutingMode = Literal[
    "local_first", "hybrid_complex_cloud", "local_only", "cloud_only_workers"
]
ReasoningEffort = Literal["none", "low", "high", "max"]
ToolRisk = Literal["read_only", "workspace_write", "external", "system"]


def _normalize_http_url(value: str, *, field_name: str) -> str:
    """Validate an absolute HTTP(S) URL, strip whitespace/trailing slash."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} 必须是字符串")
    normalized = value.strip().rstrip("/")
    if not normalized:
        raise ValueError(f"{field_name} 不能为空")
    parts = urlsplit(normalized)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ValueError(f"{field_name} 必须是 http:// 或 https:// 开头的绝对地址")
    if parts.username is not None or parts.password is not None:
        raise ValueError(f"{field_name} 不能在 URL 中嵌入用户名或密码")
    return normalized


class Settings(BaseSettings):
    """Validated runtime settings for the ANT NEST engine."""

    model_config = SettingsConfigDict(
        env_prefix="ANT_",
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        case_sensitive=False,
    )

    # ------------------------------------------------------------------ secrets
    deepseek_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("DEEPSEEK_API_KEY"),
        description="DeepSeek API key; read from the environment or local .env only.",
    )
    deepseek_base_url: str = Field(
        default="https://api.deepseek.com",
        validation_alias=AliasChoices("DEEPSEEK_BASE_URL"),
        description="DeepSeek OpenAI-compatible API base URL (without /chat/completions).",
    )

    # ------------------------------------------------------------------ general
    environment: Literal["dev", "test", "prod"] = "dev"
    data_dir: Path = Path("data")
    pricing_file: Path = Path("config/pricing.json")
    # Legacy keeps the V0.2 call structure; fast/balanced/deep are opt-in.
    execution_mode: ExecutionMode = ExecutionMode.LEGACY

    # ------------------------------------------------------------------ logging
    log_level: LogLevel = "INFO"
    log_to_console: bool = True
    log_max_bytes: int = Field(default=10 * 1024 * 1024, ge=1024, le=512 * 1024 * 1024)
    log_backup_count: int = Field(default=5, ge=0, le=50)

    # ------------------------------------------------------------------ DeepSeek model roles
    queen_model: str = "deepseek-v4-pro"
    queen_thinking: bool = True
    queen_reasoning_effort: ReasoningEffort = "high"
    queen_max_tokens: int = Field(default=32768, ge=1, le=393216)
    # Final synthesis does not need the planner's deep reasoning budget.
    queen_synthesis_thinking: bool = False
    queen_synthesis_reasoning_effort: ReasoningEffort = "none"
    # A single accepted task artifact is already the deliverable; skip rewriting it.
    single_task_fast_synthesis: bool = True
    # Short, self-contained goals can be answered by the Queen in one call.
    fast_path_enabled: bool = True
    fast_path_max_prompt_chars: int = Field(default=180, ge=1, le=10000)
    fast_path_max_tokens: int = Field(default=2048, ge=1, le=393216)
    streaming_enabled: bool = True
    # Mode-specific planning budgets (BALANCED/DEEP).
    balanced_plan_thinking: bool = False
    balanced_plan_max_tokens: int = Field(default=8192, ge=1, le=393216)
    balanced_plan_max_tasks: int = Field(default=3, ge=1, le=100)
    deep_plan_max_tasks: int = Field(default=5, ge=1, le=100)
    # Deterministic Python review is the default in BALANCED/DEEP; code and
    # high-complexity tasks may additionally ask the Queen for a review.
    balanced_cloud_review_complexity: int = Field(default=5, ge=1, le=5)
    deep_cloud_review_complexity: int = Field(default=4, ge=1, le=5)

    # ------------------------------------------------------------------ context / shared memory
    context_summary_first: bool = True
    upstream_max_total_chars: int = Field(default=16000, ge=1000, le=200000)
    upstream_per_artifact_chars: int = Field(default=6000, ge=500, le=100000)
    upstream_small_content_chars: int = Field(default=1200, ge=100, le=100000)
    worker_memory_max_chars: int = Field(default=8000, ge=500, le=100000)
    review_max_artifact_chars: int = Field(default=12000, ge=1000, le=200000)
    review_max_upstream_chars: int = Field(default=4000, ge=500, le=200000)
    synthesis_max_total_chars: int = Field(default=32000, ge=1000, le=500000)
    synthesis_per_artifact_chars: int = Field(default=8000, ge=500, le=200000)
    worker_tool_result_max_chars: int = Field(default=4000, ge=100, le=100000)
    shared_artifact_files_enabled: bool = True
    task_cache_enabled: bool = True
    task_cache_ttl_seconds: int = Field(default=3600, ge=1, le=2592000)
    task_cache_max_entries: int = Field(default=500, ge=1, le=50000)

    verifier_model: str = "deepseek-flash"
    verifier_thinking: bool = False
    verifier_reasoning_effort: ReasoningEffort = "none"
    verifier_max_tokens: int = Field(default=4096, ge=1, le=393216)

    cloud_worker_model: str = "deepseek-flash"
    cloud_worker_thinking: bool = False
    cloud_worker_reasoning_effort: ReasoningEffort = "none"
    cloud_worker_max_tokens: int = Field(default=8192, ge=1, le=393216)

    # Provider selection: built-in "deepseek"/"ollama" or an enabled provider plugin.
    queen_provider: str = "deepseek"
    cloud_worker_provider: str = "deepseek"

    # ------------------------------------------------------------------ HTTP / retry
    llm_timeout_seconds: float = Field(default=600.0, gt=0.0)
    llm_connect_timeout_seconds: float = Field(default=10.0, gt=0.0)
    provider_max_retries: int = Field(default=2, ge=0, le=5)
    provider_backoff_base_seconds: float = Field(default=1.0, gt=0.0)
    provider_backoff_max_seconds: float = Field(default=30.0, gt=0.0)

    # ------------------------------------------------------------------ budgets
    # 0 means "no cap" for both budget fields.
    default_budget_usd: Decimal = Field(default=Decimal("2.00"), ge=0)
    default_token_budget: int = Field(default=0, ge=0)
    # Per-goal hard caps on actual cloud-provider attempts. 0 = unlimited.
    api_call_budget_fast: int = Field(default=1, ge=0)
    api_call_budget_balanced: int = Field(default=2, ge=0)
    api_call_budget_deep: int = Field(default=3, ge=0)
    api_call_budget_legacy: int = Field(default=0, ge=0)

    # ------------------------------------------------------------------ routing / scheduling
    routing_mode: RoutingMode = "local_first"
    allow_cloud_workers: bool = True
    cloud_complexity_threshold: int = Field(default=4, ge=1, le=5)
    max_workers: int = Field(default=4, ge=1, le=64)
    max_local_workers: int = Field(default=2, ge=0, le=64)
    max_cloud_workers: int = Field(default=2, ge=0, le=64)
    max_tasks: int = Field(default=24, ge=1, le=100)
    max_task_attempts: int = Field(default=3, ge=1, le=5)
    plan_repair_attempts: int = Field(default=1, ge=0, le=3)
    task_timeout_seconds: float = Field(default=900.0, ge=0.0, le=86400.0)
    allow_partial_results: bool = False
    require_llm_review: bool = True
    tool_max_steps: int = Field(default=4, ge=0, le=10)
    tool_timeout_seconds: float = Field(default=10.0, gt=0.0, le=300.0)
    tool_max_calls_per_run: int = Field(default=8, ge=0, le=100)
    validator_timeout_seconds: float = Field(default=30.0, gt=0.0, le=600.0)
    scheduler_tick_seconds: float = Field(default=1.0, ge=0.05, le=30.0)
    adaptive_concurrency_enabled: bool = True
    gpu_high_percent: float = Field(default=85.0, gt=0.0, le=100.0)
    local_slowdown_ratio: float = Field(default=1.5, ge=1.0, le=10.0)
    model_queue_cloud_limit: int = Field(default=4, ge=1, le=128)
    model_queue_local_limit: int = Field(default=1, ge=1, le=128)
    model_queue_other_limit: int = Field(default=2, ge=1, le=128)
    model_queue_wait_timeout_seconds: float = Field(default=900.0, gt=0.0, le=86400.0)
    priority_aging_cap: int = Field(default=20, ge=0, le=50)
    priority_aging_interval_seconds: float = Field(default=60.0, gt=0.0)
    priority_aging_step: int = Field(default=1, ge=0, le=50)
    engine_lease_ttl_seconds: int = Field(default=60, ge=15, le=3600)
    heartbeat_interval_seconds: int = Field(default=15, ge=5, le=600)

    # ------------------------------------------------------------------ local resources / Ollama
    resource_sample_interval_seconds: float = Field(default=2.0, ge=0.2, le=60.0)
    cpu_high_percent: float = Field(default=85.0, gt=0.0, le=100.0)
    min_available_ram_mb: int = Field(default=1024, ge=0, le=1_048_576)
    min_free_vram_mb: int = Field(default=512, ge=0, le=1_048_576)
    gpu_index: int = Field(default=0, ge=0, le=32)
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_keep_alive: str = Field(default="30m", min_length=1, max_length=32)
    ollama_keep_alive_low_memory: str = Field(default="1m", min_length=1, max_length=32)
    ollama_warmup_enabled: bool = True
    ollama_warmup_timeout_seconds: float = Field(default=60.0, gt=0.0, le=600.0)
    ollama_model_small: str | None = None
    ollama_model_strong: str | None = None
    ollama_model_small_vram_mb: int = Field(default=2048, ge=0, le=1_048_576)
    ollama_model_strong_vram_mb: int = Field(default=3072, ge=0, le=1_048_576)
    ollama_model_small_ram_mb: int = Field(default=1024, ge=0, le=1_048_576)
    ollama_model_strong_ram_mb: int = Field(default=2048, ge=0, le=1_048_576)
    ollama_num_ctx: int = Field(default=8192, ge=512, le=1_048_576)
    ollama_max_output_tokens: int = Field(default=4096, ge=1, le=1_048_576)

    # ------------------------------------------------------------------ plugins / tools
    enabled_plugins: list[str] = Field(default_factory=list)
    plugin_dirs: list[Path] = Field(default_factory=list)
    allowed_tool_risks: list[ToolRisk] = Field(default_factory=lambda: ["read_only"])

    # ------------------------------------------------------------------ validators
    @field_validator("deepseek_api_key", mode="before")
    @classmethod
    def _blank_api_key_to_none(cls, value: object) -> object:
        if value is None:
            return None
        raw = value.get_secret_value() if isinstance(value, SecretStr) else value
        if isinstance(raw, str):
            stripped = raw.strip()
            if not stripped:
                return None
            if isinstance(value, SecretStr):
                return SecretStr(stripped)
            return stripped
        return value

    @field_validator("deepseek_base_url")
    @classmethod
    def _check_deepseek_url(cls, value: str) -> str:
        return _normalize_http_url(value, field_name="deepseek_base_url")

    @field_validator("ollama_base_url")
    @classmethod
    def _check_ollama_url(cls, value: str) -> str:
        return _normalize_http_url(value, field_name="ollama_base_url")

    @field_validator("ollama_keep_alive", "ollama_keep_alive_low_memory")
    @classmethod
    def _normalize_ollama_keep_alive(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("ollama_keep_alive 不能为空")
        return cleaned

    @field_validator("queen_provider", "cloud_worker_provider")
    @classmethod
    def _normalize_provider_names(cls, value: str) -> str:
        name = value.strip().lower()
        if re.fullmatch(r"[a-z][a-z0-9_-]{1,63}", name) is None:
            raise ValueError("Provider 名称必须匹配 ^[a-z][a-z0-9_-]{1,63}$")
        return name

    @field_validator("queen_model", "verifier_model", "cloud_worker_model")
    @classmethod
    def _check_model_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("模型名称不能为空")
        return stripped

    @field_validator("ollama_model_small", "ollama_model_strong", mode="before")
    @classmethod
    def _blank_local_model_to_none(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @field_validator("enabled_plugins")
    @classmethod
    def _normalize_enabled_plugins(cls, values: list[str]) -> list[str]:
        result: list[str] = []
        seen: set[str] = set()
        for item in values:
            name = item.strip()
            if name and name not in seen:
                seen.add(name)
                result.append(name)
        return result

    @field_validator("allowed_tool_risks")
    @classmethod
    def _dedupe_tool_risks(cls, values: list[ToolRisk]) -> list[ToolRisk]:
        result: list[ToolRisk] = []
        for risk in values:
            if risk not in result:
                result.append(risk)
        return result

    @model_validator(mode="after")
    def _check_consistency(self) -> "Settings":
        if self.max_local_workers + self.max_cloud_workers <= 0:
            raise ValueError(
                "max_local_workers 与 max_cloud_workers 不能同时为 0"
            )
        if self.heartbeat_interval_seconds >= self.engine_lease_ttl_seconds:
            raise ValueError(
                "heartbeat_interval_seconds 必须小于 engine_lease_ttl_seconds"
            )
        if self.provider_backoff_max_seconds < self.provider_backoff_base_seconds:
            raise ValueError(
                "provider_backoff_max_seconds 必须大于等于 provider_backoff_base_seconds"
            )
        for role in ("queen", "verifier", "cloud_worker"):
            thinking = bool(getattr(self, f"{role}_thinking"))
            effort = getattr(self, f"{role}_reasoning_effort")
            if thinking and effort == "none":
                raise ValueError(
                    f"{role}: thinking=true 时 reasoning_effort 不能为 none"
                )
            if not thinking and effort != "none":
                raise ValueError(
                    f"{role}: thinking=false 时 reasoning_effort 必须为 none"
                )
        return self

    # ------------------------------------------------------------------ helpers
    @property
    def has_deepseek_key(self) -> bool:
        return self.deepseek_api_key is not None

    def require_deepseek_api_key(self) -> str:
        """Return the raw key for an outbound Authorization header only.

        Never log or persist the return value.
        """
        if self.deepseek_api_key is None:
            raise ConfigError(
                "未设置 DEEPSEEK_API_KEY。请在环境变量或项目根目录 .env 中配置后重试。"
            )
        return self.deepseek_api_key.get_secret_value()

    def api_call_budget_for_mode(self, mode: ExecutionMode) -> int:
        """Return the configured per-goal cloud attempt cap for ``mode``."""
        if mode is ExecutionMode.FAST:
            return self.api_call_budget_fast
        if mode is ExecutionMode.BALANCED:
            return self.api_call_budget_balanced
        if mode is ExecutionMode.DEEP:
            return self.api_call_budget_deep
        return self.api_call_budget_legacy

    @property
    def db_path(self) -> Path:
        return self.data_dir / "ant_nest.db"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def log_file(self) -> Path:
        return self.logs_dir / "ant_nest.log"

    @property
    def outputs_dir(self) -> Path:
        return self.data_dir / "outputs"

    @property
    def workspaces_dir(self) -> Path:
        return self.data_dir / "workspaces"

    def ensure_runtime_dirs(self) -> None:
        """Create runtime directories; raise ConfigError with a clear cause."""
        for directory in (
            self.data_dir,
            self.logs_dir,
            self.outputs_dir,
            self.workspaces_dir,
        ):
            try:
                directory.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise ConfigError(f"无法创建运行时目录 {directory}: {exc}") from exc

    def public_summary(self) -> dict[str, object]:
        """Return a log/CLI-safe summary that never contains secret values."""
        return {
            "environment": self.environment,
            "data_dir": str(self.data_dir),
            "deepseek_base_url": self.deepseek_base_url,
            "deepseek_api_key": "SET" if self.has_deepseek_key else "UNSET",
            "queen_model": self.queen_model,
            "queen_synthesis_thinking": self.queen_synthesis_thinking,
            "single_task_fast_synthesis": self.single_task_fast_synthesis,
            "fast_path_enabled": self.fast_path_enabled,
            "streaming_enabled": self.streaming_enabled,
            "execution_mode": self.execution_mode.value,
            "api_call_budgets": {
                "fast": self.api_call_budget_fast,
                "balanced": self.api_call_budget_balanced,
                "deep": self.api_call_budget_deep,
                "legacy": self.api_call_budget_legacy,
            },
            "task_cache_enabled": self.task_cache_enabled,
            "context_summary_first": self.context_summary_first,
            "adaptive_concurrency_enabled": self.adaptive_concurrency_enabled,
            "allow_partial_results": self.allow_partial_results,
            "task_timeout_seconds": self.task_timeout_seconds,
            "verifier_model": self.verifier_model,
            "cloud_worker_model": self.cloud_worker_model,
            "queen_provider": self.queen_provider,
            "cloud_worker_provider": self.cloud_worker_provider,
            "ollama_base_url": self.ollama_base_url,
            "ollama_keep_alive": self.ollama_keep_alive,
            "ollama_warmup_enabled": self.ollama_warmup_enabled,
            "ollama_models": [
                model
                for model in (self.ollama_model_small, self.ollama_model_strong)
                if model is not None
            ],
            "routing_mode": self.routing_mode,
            "allow_cloud_workers": self.allow_cloud_workers,
            "default_budget_usd": str(self.default_budget_usd),
            "default_token_budget": self.default_token_budget,
            "max_workers": self.max_workers,
            "max_local_workers": self.max_local_workers,
            "max_cloud_workers": self.max_cloud_workers,
            "max_tasks": self.max_tasks,
            "max_task_attempts": self.max_task_attempts,
            "model_queue_limits": {
                "cloud": self.model_queue_cloud_limit,
                "local": self.model_queue_local_limit,
                "other": self.model_queue_other_limit,
            },
            "log_level": self.log_level,
            "enabled_plugins": list(self.enabled_plugins),
        }


def load_settings(env_file: str | Path | None = ".env") -> Settings:
    """Load settings, optionally from a specific dotenv file.

    Environment variables always take precedence over dotenv values. Pass
    ``env_file=None`` to disable dotenv loading entirely (used by tests).
    """
    env_file_arg = None if env_file is None else str(env_file)
    return Settings(_env_file=env_file_arg)  # type: ignore[call-arg]
