"""Tests for Windows desktop shortcut and scheduled-task helper scripts."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"


def _powershell() -> str:
    executable = shutil.which("powershell") or shutil.which("pwsh")
    if not executable:
        pytest.skip("PowerShell is not available in this environment")
    return executable


def _run_script(name: str, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            _powershell(),
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(SCRIPTS / name),
            *arguments,
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_new_powershell_scripts_parse() -> None:
    powershell = _powershell()
    names = [
        "start.ps1",
        "create_desktop_shortcut.ps1",
        "run_goal.ps1",
        "register_goal_task.ps1",
        "unregister_goal_task.ps1",
    ]
    for name in names:
        path = SCRIPTS / name
        assert path.is_file(), name
        escaped = str(path).replace("'", "''")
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
        assert result.returncode == 0, f"{name}: {result.stderr or result.stdout}"


def test_create_desktop_shortcut_creates_working_lnk(tmp_path: Path) -> None:
    result = _run_script(
        "create_desktop_shortcut.ps1",
        "-Name",
        "ANT NEST Test",
        "-Destination",
        str(tmp_path),
    )
    assert result.returncode == 0, result.stderr
    assert "Desktop shortcut created" in result.stdout
    shortcut = tmp_path / "ANT NEST Test.lnk"
    assert shortcut.is_file()

    escaped = str(shortcut).replace("'", "''")
    verify_script = (
        "$shell = New-Object -ComObject WScript.Shell; "
        f"$shortcut = $shell.CreateShortcut('{escaped}'); "
        "Write-Output $shortcut.TargetPath; "
        "Write-Output $shortcut.WorkingDirectory"
    )
    verify = subprocess.run(
        [_powershell(), "-NoProfile", "-Command", verify_script],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert verify.returncode == 0, verify.stderr
    lines = [line.strip() for line in verify.stdout.splitlines() if line.strip()]
    assert Path(lines[0]) == ROOT / "start.bat"
    assert Path(lines[1]) == ROOT


def test_run_and_task_scripts_dry_run() -> None:
    run = _run_script(
        "run_goal.ps1",
        "-Goal",
        "Test goal",
        "-BudgetUsd",
        "1.5",
        "-TokenBudget",
        "5000",
        "-NoCloudWorkers",
        "-DryRun",
    )
    assert run.returncode == 0, run.stderr
    assert str(ROOT / ".venv" / "Scripts" / "python.exe") in run.stdout
    assert "-m ant_nest run Test goal" in run.stdout
    assert "--budget-usd 1.5" in run.stdout
    assert "--token-budget 5000" in run.stdout
    assert "--no-cloud-workers" in run.stdout

    register = _run_script(
        "register_goal_task.ps1",
        "-Goal",
        'Test "quoted" goal',
        "-TaskName",
        "ANT NEST Test Task",
        "-At",
        "09:30",
        "-BudgetUsd",
        "1.50",
        "-NoCloudWorkers",
        "-DryRun",
    )
    assert register.returncode == 0, register.stderr
    assert "Task name: ANT NEST Test Task" in register.stdout
    assert "Schedule: daily at 09:30" in register.stdout
    assert "First run:" in register.stdout
    assert str(SCRIPTS / "run_goal.ps1") in register.stdout
    assert '-Goal "Test \\"quoted\\" goal"' in register.stdout
    assert "-NoCloudWorkers" in register.stdout
    assert str(ROOT) in register.stdout

    unregister = _run_script(
        "unregister_goal_task.ps1",
        "-TaskName",
        "ANT NEST Test Task",
        "-DryRun",
    )
    assert unregister.returncode == 0, unregister.stderr
    assert "Would remove scheduled task: ANT NEST Test Task" in unregister.stdout


def test_register_goal_task_rejects_invalid_time() -> None:
    result = _run_script(
        "register_goal_task.ps1",
        "-Goal",
        "Test goal",
        "-At",
        "9:30",
        "-DryRun",
    )
    assert result.returncode != 0
    assert "HH:mm" in (result.stderr + result.stdout)
