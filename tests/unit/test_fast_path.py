"""Tests for the conservative simple-goal fast-path classifier."""

from __future__ import annotations

from pathlib import Path

from ant_nest.config import Settings
from ant_nest.core.fast_path import should_use_direct_fast_path
from ant_nest.schemas import Goal


def _settings(tmp_path: Path, **overrides: object) -> Settings:
    return Settings(_env_file=None, data_dir=tmp_path / "data", **overrides)


def _goal(prompt: str, **overrides: object) -> Goal:
    values = {"prompt": prompt, "title": prompt[:80]}
    values.update(overrides)
    return Goal(**values)


def test_short_self_contained_goals_use_direct_fast_path(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    assert should_use_direct_fast_path(
        _goal("用三句话说明太阳能的优势"), settings=settings
    )
    assert should_use_direct_fast_path(
        _goal("什么是光合作用？"), settings=settings
    )
    assert should_use_direct_fast_path(
        _goal("What is photosynthesis?"), settings=settings
    )


def test_complex_or_constrained_goals_keep_full_workflow(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    assert not should_use_direct_fast_path(
        _goal("请检查仓库代码并修复测试"), settings=settings
    )
    assert not should_use_direct_fast_path(
        _goal("请写一份关于太阳能优缺点与数据的完整报告，并给出结论"),
        settings=settings,
    )
    assert not should_use_direct_fast_path(
        _goal("用三句话说明太阳能的优势", constraints=["必须引用最新数据"]),
        settings=settings,
    )
    assert not should_use_direct_fast_path(
        _goal("用三句话说明太阳能的优势", acceptance_criteria=["至少三句"]),
        settings=settings,
    )
    assert not should_use_direct_fast_path(
        _goal("用三句话说明太阳能的优势"),
        settings=settings,
        available_tools=("workspace_reader",),
    )
    assert not should_use_direct_fast_path(
        _goal("用三句话说明太阳能的优势"),
        settings=_settings(tmp_path, fast_path_enabled=False),
    )
    assert not should_use_direct_fast_path(
        _goal("说明" + "很长" * 200), settings=settings
    )
