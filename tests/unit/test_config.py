"""Tests for configuration loading, validation and secret handling."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from ant_nest.config import Settings, load_settings
from ant_nest.errors import ConfigError


def _make_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **env: object) -> Settings:
    monkeypatch.setenv("ANT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ANT_LOG_TO_CONSOLE", "false")
    for key, value in env.items():
        monkeypatch.setenv(key, str(value))
    return load_settings(env_file=None)


def test_defaults_without_environment() -> None:
    settings = load_settings(env_file=None)

    assert settings.queen_model == "deepseek-v4-pro"
    assert settings.queen_thinking is True
    assert settings.queen_reasoning_effort == "high"
    assert settings.queen_synthesis_thinking is False
    assert settings.queen_synthesis_reasoning_effort == "none"
    assert settings.single_task_fast_synthesis is True
    assert settings.fast_path_enabled is True
    assert settings.fast_path_max_prompt_chars == 180
    assert settings.fast_path_max_tokens == 2048
    assert settings.verifier_model == "deepseek-flash"
    assert settings.verifier_thinking is False
    assert settings.cloud_worker_model == "deepseek-flash"
    assert settings.deepseek_base_url == "https://api.deepseek.com"
    assert settings.ollama_base_url == "http://127.0.0.1:11434"
    assert settings.ollama_keep_alive == "30m"
    assert settings.ollama_keep_alive_low_memory == "1m"
    assert settings.ollama_warmup_enabled is True
    assert settings.ollama_model_small is None
    assert settings.ollama_model_strong is None

    assert settings.routing_mode == "local_first"
    assert settings.allow_cloud_workers is True
    assert settings.max_workers == 4
    assert settings.max_local_workers == 2
    assert settings.max_cloud_workers == 2
    assert settings.max_tasks == 24
    assert settings.max_task_attempts == 3
    assert settings.task_timeout_seconds == 900.0
    assert settings.allow_partial_results is False
    assert settings.adaptive_concurrency_enabled is True
    assert settings.model_queue_cloud_limit == 4
    assert settings.model_queue_local_limit == 1
    assert settings.model_queue_other_limit == 2

    assert settings.default_budget_usd == Decimal("2.00")
    assert settings.default_token_budget == 0
    assert settings.enabled_plugins == []
    assert settings.plugin_dirs == []
    assert settings.allowed_tool_risks == ["read_only"]

    assert settings.db_path == Path("data") / "ant_nest.db"
    assert settings.log_file == Path("data") / "logs" / "ant_nest.log"
    assert settings.outputs_dir == Path("data") / "outputs"
    assert settings.workspaces_dir == Path("data") / "workspaces"

    assert settings.has_deepseek_key is False
    with pytest.raises(ConfigError):
        settings.require_deepseek_api_key()


def test_dotenv_loading_and_environment_precedence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dotenv = tmp_path / "test.env"
    dotenv.write_text(
        "\n".join(
            [
                "DEEPSEEK_API_KEY=sk-from-dotenv-1234567890",
                "DEEPSEEK_BASE_URL=https://api.deepseek.example/v1/",
                "ANT_QUEEN_MODEL=dotenv-queen",
                'ANT_ENABLED_PLUGINS=["alpha", "beta", "alpha"]',
                'ANT_PLUGIN_DIRS=["plugins_a", "plugins_b"]',
                'ANT_ALLOWED_TOOL_RISKS=["read_only", "workspace_write"]',
                "ANT_OLLAMA_MODEL_SMALL=",
                "ANT_OLLAMA_MODEL_STRONG=  local-strong  ",
                "ANT_LOG_TO_CONSOLE=false",
            ]
        ),
        encoding="utf-8",
    )

    settings = load_settings(env_file=dotenv)

    assert settings.require_deepseek_api_key() == "sk-from-dotenv-1234567890"
    assert settings.deepseek_base_url == "https://api.deepseek.example/v1"
    assert settings.queen_model == "dotenv-queen"
    assert settings.enabled_plugins == ["alpha", "beta"]
    assert settings.plugin_dirs == [Path("plugins_a"), Path("plugins_b")]
    assert settings.allowed_tool_risks == ["read_only", "workspace_write"]
    assert settings.ollama_model_small is None
    assert settings.ollama_model_strong == "local-strong"
    assert settings.log_to_console is False

    # Real environment variables override dotenv values; remaining values still load.
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-from-env-0987654321")
    monkeypatch.setenv("ANT_QUEEN_MODEL", "env-queen")
    overridden = load_settings(env_file=dotenv)

    assert overridden.require_deepseek_api_key() == "sk-from-env-0987654321"
    assert overridden.queen_model == "env-queen"
    assert overridden.enabled_plugins == ["alpha", "beta"]
    assert overridden.ollama_model_strong == "local-strong"


def test_env_only_prefix_and_list_parsing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _make_settings(
        monkeypatch,
        tmp_path,
        ANT_QUEEN_MODEL="env-model",
        ANT_ENABLED_PLUGINS='["p1", " p2 ", "", "p1"]',
        ANT_PLUGIN_DIRS='["one", "two"]',
        ANT_OLLAMA_MODEL_SMALL="small-local",
        ANT_ROUTING_MODE="local_only",
        ANT_MAX_TASKS="12",
    )

    assert settings.queen_model == "env-model"
    assert settings.enabled_plugins == ["p1", "p2"]
    assert settings.plugin_dirs == [Path("one"), Path("two")]
    assert settings.ollama_model_small == "small-local"
    assert settings.routing_mode == "local_only"
    assert settings.max_tasks == 12


def test_secret_is_never_exposed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    secret = "sk-super-secret-value-1234567890"
    settings = _make_settings(monkeypatch, tmp_path, DEEPSEEK_API_KEY=secret)

    assert settings.has_deepseek_key is True
    assert settings.require_deepseek_api_key() == secret
    assert secret not in repr(settings)
    assert secret not in str(settings)
    assert secret not in settings.model_dump_json()
    assert secret not in str(settings.model_dump())

    summary = settings.public_summary()
    assert summary["deepseek_api_key"] == "SET"
    assert summary["queen_model"] == "deepseek-v4-pro"
    assert secret not in json.dumps(summary, ensure_ascii=False)


def test_blank_api_key_becomes_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _make_settings(monkeypatch, tmp_path, DEEPSEEK_API_KEY="   ")
    assert settings.deepseek_api_key is None
    assert settings.has_deepseek_key is False


def test_require_api_key_returns_value_when_present(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _make_settings(monkeypatch, tmp_path, DEEPSEEK_API_KEY="sk-test-1234567890")
    assert settings.require_deepseek_api_key() == "sk-test-1234567890"


def test_ensure_runtime_dirs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    data_dir = tmp_path / "nested" / "runtime"
    monkeypatch.setenv("ANT_DATA_DIR", str(data_dir))
    settings = load_settings(env_file=None)

    assert not data_dir.exists()
    settings.ensure_runtime_dirs()

    assert data_dir.is_dir()
    assert settings.logs_dir.is_dir()
    assert settings.outputs_dir.is_dir()
    assert settings.workspaces_dir.is_dir()
    assert not settings.log_file.exists()


def test_ensure_runtime_dirs_reports_unwritable_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    blocker = tmp_path / "blocked"
    blocker.write_text("not a directory", encoding="utf-8")
    monkeypatch.setenv("ANT_DATA_DIR", str(blocker))
    settings = load_settings(env_file=None)

    with pytest.raises(ConfigError, match="运行时目录"):
        settings.ensure_runtime_dirs()


@pytest.mark.parametrize(
    ("env", "message_part"),
    [
        ({"DEEPSEEK_BASE_URL": "ftp://example.com"}, "http"),
        ({"DEEPSEEK_BASE_URL": "https://user:pass@example.com"}, "用户名或密码"),
        ({"ANT_OLLAMA_BASE_URL": "not-a-url"}, "ollama_base_url"),
    ],
)
def test_invalid_urls_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
    message_part: str,
) -> None:
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(ValidationError) as excinfo:
        load_settings(env_file=None)
    assert message_part in str(excinfo.value)


def test_cross_field_validation() -> None:
    with pytest.raises(ValidationError, match="max_local_workers"):
        Settings(_env_file=None, max_local_workers=0, max_cloud_workers=0)

    with pytest.raises(ValidationError, match="heartbeat_interval_seconds"):
        Settings(_env_file=None, engine_lease_ttl_seconds=60, heartbeat_interval_seconds=60)

    with pytest.raises(ValidationError, match="provider_backoff_max_seconds"):
        Settings(
            _env_file=None,
            provider_backoff_base_seconds=10.0,
            provider_backoff_max_seconds=5.0,
        )

    with pytest.raises(ValidationError, match="queen"):
        Settings(_env_file=None, queen_thinking=False)

    with pytest.raises(ValidationError, match="verifier"):
        Settings(_env_file=None, verifier_thinking=True)


def test_field_bounds_and_choices() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, queen_model="   ")
    with pytest.raises(ValidationError):
        Settings(_env_file=None, log_level="TRACE")
    with pytest.raises(ValidationError):
        Settings(_env_file=None, queen_max_tokens=0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, max_task_attempts=6)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, routing_mode="unknown")
    with pytest.raises(ValidationError):
        Settings(_env_file=None, default_budget_usd=Decimal("-0.01"))


def test_missing_dotenv_file_is_ignored(tmp_path: Path) -> None:
    settings = load_settings(env_file=tmp_path / "does-not-exist.env")
    assert settings.queen_model == "deepseek-v4-pro"
