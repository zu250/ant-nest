"""Tests for the bundled offline_demo provider and demo.env smoke config."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from ant_nest.cli import main
from ant_nest.config import Settings, load_settings
from ant_nest.storage import Database, GoalRepository, LLMCallRepository

ROOT = Path(__file__).resolve().parents[2]
DEMO_ENV = ROOT / "config" / "demo.env"


async def _read_goal_and_calls(settings: Settings) -> tuple[str | None, list[str], int]:
    db = Database(settings.db_path)
    await db.initialize()
    try:
        goals = await GoalRepository(db).list(limit=1)
        if not goals:
            return None, [], 0
        records = await LLMCallRepository(db).list_by_goal(goals[0].id)
        return goals[0].status.value, [record.provider for record in records], len(records)
    finally:
        await db.close()


def test_demo_env_files_exist() -> None:
    assert DEMO_ENV.is_file()
    text = DEMO_ENV.read_text(encoding="utf-8")
    assert "offline_demo" in text
    assert not any(line.strip().startswith("DEEPSEEK_API_KEY=") for line in text.splitlines())
    assert (ROOT / "plugins" / "offline_demo.py").is_file()


def test_offline_demo_runs_without_api_key_or_extra_services(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("ANT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    exit_code = main(
        [
            "--env-file",
            str(DEMO_ENV),
            "run",
            "用三句话说明太阳能的优势",
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 0, captured.err
    assert "目标完成" in captured.out
    assert "任务：1/1 完成" in captured.out
    finals = list((tmp_path / "data" / "outputs").glob("*/final.md"))
    assert len(finals) == 1
    final_text = finals[0].read_text(encoding="utf-8")
    assert "离线演示交付物" in final_text
    assert "不代表真实模型能力" in final_text

    settings = load_settings(env_file=str(DEMO_ENV))
    assert settings.has_deepseek_key is False
    status, providers, call_count = asyncio.run(_read_goal_and_calls(settings))
    assert status == "completed"
    assert call_count == 4
    assert providers == ["offline_demo"] * 4
