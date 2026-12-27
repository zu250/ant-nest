"""Tests for the Windows source-release packaging script."""

from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "build_release.ps1"


def _powershell() -> str:
    executable = shutil.which("powershell") or shutil.which("pwsh")
    if not executable:
        pytest.skip("PowerShell is not available in this environment")
    return executable


def test_build_release_script_parses() -> None:
    powershell = _powershell()
    assert SCRIPT.is_file()
    escaped = str(SCRIPT).replace("'", "''")
    parse = (
        "$errors=$null; "
        f"[System.Management.Automation.Language.Parser]::ParseFile('{escaped}', "
        "[ref]$null, [ref]$errors) | Out-Null; "
        "if ($errors) { $errors | ForEach-Object { $_.Message }; exit 1 }"
    )
    result = subprocess.run(
        [powershell, "-NoProfile", "-Command", parse],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_build_release_creates_clean_archive(tmp_path: Path) -> None:
    output_dir = tmp_path / "dist"
    result = subprocess.run(
        [
            _powershell(),
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(SCRIPT),
            "-OutputDir",
            str(output_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert "Release package created" in result.stdout

    version = "0.1.0"
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for line in pyproject.splitlines():
        if line.strip().startswith("version"):
            version = line.split("=", 1)[1].strip().strip('"')
            break
    archive = output_dir / f"ant-nest-{version}.zip"
    assert archive.is_file()
    assert not (output_dir / f"ant-nest-{version}").exists()

    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        prefix = f"ant-nest-{version}/"
        assert names and all(name.startswith(prefix) for name in names)
        assert all("\\" not in name for name in names)

        required = [
            "README.md",
            "LICENSE",
            "pyproject.toml",
            ".env.example",
            "start.bat",
            "package.json",
            "config/pricing.json",
            "plugins/workspace_reader.py",
            "plugins/placeholder_validator.py",
            "plugins/openai_compatible.py",
            "scripts/start.ps1",
            "scripts/build_release.ps1",
            "scripts/register_goal_task.ps1",
            "dsh-plugin/index.js",
            "dsh-plugin/bootstrap.js",
            "dsh-plugin/package.json",
            "src/ant_nest/cli.py",
            "src/ant_nest/core/engine.py",
            "tests/unit/test_engine_lease.py",
        ]
        for relative in required:
            assert prefix + relative in names, relative
        assert any(name.endswith("src/ant_nest/__init__.py") for name in names)

        forbidden_parts = {
            ".env",
            ".venv",
            "data",
            "dist",
            "__pycache__",
            ".pytest_cache",
            ".tmp",
            "pytest-of-Administrator",
        }
        for name in names:
            parts = name.split("/")
            assert not (forbidden_parts & set(parts)), name
            assert not name.endswith((".pyc", ".pyo")), name
        assert not any("/.env.example" not in name and name.endswith("/.env") for name in names)
        assert not any(part.endswith(".egg-info") for name in names for part in name.split("/"))
