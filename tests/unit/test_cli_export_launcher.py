"""Tests for export, run overrides and the Windows launcher scripts."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from decimal import Decimal
from pathlib import Path

import pytest

from ant_nest.cli import build_parser, main
from ant_nest.config import Settings, load_settings
from ant_nest.schemas import (
    Artifact,
    ArtifactKind,
    ArtifactStatus,
    Goal,
    GoalStatus,
    LLMCallRecord,
    LLMPurpose,
    Task,
    TaskStatus,
    TokenUsage,
    utc_now,
)
from ant_nest.storage import (
    ArtifactRepository,
    Database,
    GoalRepository,
    LLMCallRepository,
    TaskRepository,
)

ROOT = Path(__file__).resolve().parents[2]


async def _seed_completed_goal(settings: Settings) -> str:
    db = Database(settings.db_path)
    await db.initialize()
    try:
        goals = GoalRepository(db)
        goal = await goals.create(
            Goal(prompt="导出测试", title="导出测试", budget_usd=Decimal("2.00"), status=GoalStatus.COMPLETED)
        )
        created_at = utc_now()
        await TaskRepository(db).create(
            Task(
                goal_id=goal.id,
                plan_key="T1",
                title="导出任务",
                description="生成报告",
                acceptance_criteria=["完成"],
                status=TaskStatus.COMPLETED,
                attempts=1,
                created_at=created_at,
                updated_at=created_at,
                completed_at=created_at,
            )
        )
        final = await ArtifactRepository(db).create(
            Artifact(
                goal_id=goal.id,
                kind=ArtifactKind.FINAL,
                status=ArtifactStatus.FINAL,
                title="最终交付物",
                content="# 最终结果\n\n太阳能清洁可再生。",
            )
        )
        await goals.save(
            goal.model_copy(update={"final_artifact_id": final.id, "updated_at": utc_now()})
        )
        await LLMCallRepository(db).create(
            LLMCallRecord(
                goal_id=goal.id,
                purpose=LLMPurpose.QUEEN_PLAN,
                provider="deepseek",
                model="deepseek-v4-pro",
                usage=TokenUsage(input_tokens=100, cached_input_tokens=20, output_tokens=30),
                started_at=utc_now(),
                finished_at=utc_now(),
            )
        )
        return goal.id
    finally:
        await db.close()


def test_export_markdown_json_and_missing_goal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env_file = tmp_path / "test.env"
    env_file.write_text(
        "\n".join(
            [
                f"ANT_DATA_DIR={(tmp_path / 'data').as_posix()}",
                f"ANT_PRICING_FILE={(ROOT / 'config' / 'pricing.json').as_posix()}",
                "ANT_LOG_TO_CONSOLE=false",
            ]
        ),
        encoding="utf-8",
    )
    settings = load_settings(env_file=str(env_file))
    goal_id = asyncio.run(_seed_completed_goal(settings))

    md_code = main(["--env-file", str(env_file), "export", goal_id])
    md_out = capsys.readouterr().out
    md_path = settings.data_dir / "exports" / f"{goal_id}.md"
    assert md_code == 0
    assert "已导出" in md_out
    assert md_path.is_file()
    md_text = md_path.read_text(encoding="utf-8")
    assert "# ANT NEST 目标报告" in md_text
    assert "导出测试" in md_text
    assert "最终结果" in md_text
    assert "预算与用量" in md_text
    assert "LLM 调用次数：1" in md_text

    json_code = main(
        ["--env-file", str(env_file), "export", goal_id, "--format", "json", "--output", "-"]
    )
    json_out = capsys.readouterr().out
    assert json_code == 0
    payload = json.loads(json_out)
    assert payload["goal"]["id"] == goal_id
    assert payload["goal"]["status"] == "completed"
    assert "太阳能清洁可再生" in payload["final_artifact"]["content"]
    assert len(payload["tasks"]) == 1 and payload["tasks"][0]["status"] == "completed"
    assert len(payload["llm_calls"]) == 1
    assert payload["budget"]["spent_tokens"] == 130

    missing_code = main(
        ["--env-file", str(env_file), "export", "g_missing_goal", "--output", str(tmp_path / "missing.md")]
    )
    missing_err = capsys.readouterr().err
    assert missing_code == 1
    assert "目标不存在" in missing_err
    assert not (tmp_path / "missing.md").exists()


def test_run_parser_supports_goal_overrides() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "run",
            "测试目标",
            "--budget-usd",
            "0.5",
            "--token-budget",
            "1000",
            "--no-cloud-workers",
        ]
    )
    assert args.command == "run"
    assert args.prompt == "测试目标"
    assert args.budget_usd == Decimal("0.5")
    assert args.token_budget == 1000
    assert args.no_cloud_workers is True

    defaults = parser.parse_args(["run", "目标"])
    assert defaults.budget_usd is None
    assert defaults.token_budget is None
    assert defaults.no_cloud_workers is False


def test_windows_launcher_scripts_exist_and_ps1_parses() -> None:
    bat = ROOT / "start.bat"
    ps1 = ROOT / "scripts" / "start.ps1"
    assert bat.is_file() and ps1.is_file()
    bat_text = bat.read_text(encoding="utf-8")
    assert "powershell" in bat_text.lower()
    assert "start.ps1" in bat_text
    ps1_text = ps1.read_text(encoding="utf-8")
    assert "ant_nest doctor" in ps1_text
    assert "ant_nest run" in ps1_text
    assert ".env" in ps1_text and "notepad" in ps1_text

    powershell = shutil.which("powershell") or shutil.which("pwsh")
    if not powershell:
        pytest.skip("PowerShell is not available in this environment")
    escaped = str(ps1).replace("'", "''")
    script = (
        "$errors=$null; "
        f"[System.Management.Automation.Language.Parser]::ParseFile('{escaped}', "
        "[ref]$null, [ref]$errors) | Out-Null; "
        "if ($errors) { $errors | ForEach-Object { $_.Message }; exit 1 }"
    )
    result = subprocess.run(
        [powershell, "-NoProfile", "-Command", script],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr or result.stdout
