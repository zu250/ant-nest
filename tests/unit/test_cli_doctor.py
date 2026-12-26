"""Tests for the phase-2 CLI skeleton and configuration doctor."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ant_nest import __version__
from ant_nest.cli import main

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PRICING_FILE = PROJECT_ROOT / "config" / "pricing.json"


def _run_doctor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    *,
    env: dict[str, object] | None = None,
    env_file_content: str = "",
) -> tuple[int, str, str]:
    env_file = tmp_path / "test.env"
    env_file.write_text(env_file_content, encoding="utf-8")
    monkeypatch.setenv("ANT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ANT_LOG_TO_CONSOLE", "false")
    monkeypatch.setenv("ANT_PRICING_FILE", str(PRICING_FILE))
    for key, value in (env or {}).items():
        monkeypatch.setenv(key, str(value))

    exit_code = main(["--env-file", str(env_file), "doctor"])
    captured = capsys.readouterr()
    return exit_code, captured.out, captured.err


def test_doctor_reports_warnings_without_secrets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code, out, err = _run_doctor(monkeypatch, tmp_path, capsys)

    assert exit_code == 0
    assert err == ""
    assert "[PASS] Python" in out
    assert "[PASS] 运行时目录" in out
    assert "[PASS] 定价配置" in out
    assert "[WARN] DEEPSEEK_API_KEY: 未设置" in out
    assert "[WARN] Ollama 本地模型" in out
    assert "PASS=4，WARN=2，FAIL=0" in out
    assert (tmp_path / "data" / "logs").is_dir()


def test_doctor_all_configured_never_prints_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = "sk-doctor-secret-1234567890"
    exit_code, out, err = _run_doctor(
        monkeypatch,
        tmp_path,
        capsys,
        env={
            "DEEPSEEK_API_KEY": secret,
            "ANT_OLLAMA_MODEL_SMALL": "tiny-local",
            "ANT_OLLAMA_MODEL_STRONG": "big-local",
        },
    )

    assert exit_code == 0
    assert err == ""
    assert "[PASS] DEEPSEEK_API_KEY: 已设置" in out
    assert "已配置 small=tiny-local, strong=big-local" in out
    assert "PASS=6，WARN=0，FAIL=0" in out
    assert secret not in out
    assert secret not in err


def test_doctor_fails_when_pricing_file_is_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code, out, err = _run_doctor(
        monkeypatch,
        tmp_path,
        capsys,
        env={"ANT_PRICING_FILE": str(tmp_path / "missing-pricing.json")},
    )

    assert exit_code == 1
    assert err == ""
    assert "[FAIL] 定价配置: 文件不存在" in out
    assert "FAIL=1" in out
    assert "存在失败项" in out


def test_doctor_fails_on_invalid_pricing_content(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bad_pricing = tmp_path / "bad-pricing.json"
    bad_pricing.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "models": {
                    "m": {
                        "input_cache_hit": {"peak": "0.1", "off_peak": "0.05"},
                        "input_cache_miss": {"peak": "0.2", "off_peak": "0.1"},
                        "output": {"peak": "0.3"},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    exit_code, out, _ = _run_doctor(
        monkeypatch,
        tmp_path,
        capsys,
        env={"ANT_PRICING_FILE": str(bad_pricing)},
    )

    assert exit_code == 1
    assert "[FAIL] 定价配置" in out
    assert "output 缺少 peak/off_peak" in out


def test_config_validation_error_hides_secret(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = "sk-hidden-config-error-key-123456"
    exit_code, out, err = _run_doctor(
        monkeypatch,
        tmp_path,
        capsys,
        env_file_content=(
            "ANT_QUEEN_THINKING=false\n"
            f"DEEPSEEK_API_KEY={secret}\n"
        ),
    )

    assert exit_code == 1
    assert out == ""
    assert "配置校验失败" in err
    assert "reasoning_effort" in err
    assert secret not in err
    assert secret not in out


def test_missing_explicit_env_file_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = main(["--env-file", str(tmp_path / "nope.env"), "doctor"])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "指定的环境文件不存在" in captured.err


def test_version_and_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["version"]) == 0
    assert capsys.readouterr().out.strip() == f"ant-nest {__version__}"

    assert main([]) == 0
    help_text = capsys.readouterr().out
    assert "usage: ant-nest" in help_text
    assert "doctor" in help_text
