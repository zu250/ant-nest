"""Tests for validated-result caching, summaries and context compaction."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

from ant_nest.config import Settings
from ant_nest.context.cache import (
    WORKER_PROMPT_VERSION,
    TaskResultCache,
    build_cache_descriptor,
    cache_safe_messages,
    cache_safe_result,
)
from ant_nest.context.shared import materialize_shared_artifact
from ant_nest.schemas import (
    Artifact,
    ArtifactKind,
    ArtifactStatus,
    Goal,
    OutputFormat,
    Task,
    WorkerOutput,
    utc_now,
)
from ant_nest.storage import Database
from ant_nest.workers.executor import build_worker_messages


def _settings(tmp_path: Path, **overrides: object) -> Settings:
    return Settings(_env_file=None, data_dir=tmp_path / "data", **overrides)


def _descriptor(**overrides: object):
    values = {
        "provider": "ollama",
        "model": "qwen2.5:3b",
        "prompt_version": WORKER_PROMPT_VERSION,
        "params": {"max_tokens": 64, "num_ctx": 4096},
        "task_content": {"task": "用三句话说明优势", "format": "markdown"},
        "messages": [
            {"role": "system", "content": "system schema"},
            {"role": "user", "content": "用三句话说明太阳能的优势"},
        ],
        "tool_names": [],
    }
    values.update(overrides)
    return build_cache_descriptor(**values)


def test_cache_key_changes_with_model_context_and_prompt_version() -> None:
    base = _descriptor()
    assert base.cache_key != _descriptor(model="qwen2.5:1.5b").cache_key
    assert base.cache_key != _descriptor(prompt_version="worker-v2").cache_key
    assert base.cache_key != _descriptor(
        messages=[
            {"role": "system", "content": "system schema"},
            {"role": "user", "content": "用三句话说明风能的优势"},
        ]
    ).cache_key
    assert base.cache_key != _descriptor(
        params={"max_tokens": 128, "num_ctx": 4096}
    ).cache_key
    assert base.cache_key == _descriptor().cache_key


def test_cache_safety_rejects_sensitive_and_volatile_text() -> None:
    assert cache_safe_messages([{"role": "user", "content": "用三句话说明太阳能的优势"}])
    assert not cache_safe_messages(
        [{"role": "user", "content": "请找出最新消息，并给出今天的天气"}]
    )
    assert not cache_safe_messages(
        [{"role": "user", "content": "api_key=abc123 请总结"}]
    )
    output = WorkerOutput(summary="摘要", content="干净的内容", memory_notes=[])
    assert cache_safe_result(output)
    assert not cache_safe_result(
        WorkerOutput(summary="摘要", content="password: hunter2", memory_notes=[])
    )


async def test_result_cache_roundtrip_ttl_and_hits(tmp_path: Path) -> None:
    settings = _settings(tmp_path, task_cache_ttl_seconds=60)
    db = Database(":memory:")
    await db.initialize()
    try:
        cache = TaskResultCache(settings, db)
        descriptor = _descriptor()
        output = WorkerOutput(
            summary="太阳能优势摘要",
            content="太阳能清洁且可再生。",
            memory_notes=["太阳能可再生"],
        )
        now = utc_now()
        assert await cache.put(descriptor, output, task_id="tsk_demo", now=now)
        hit = await cache.get(descriptor, now=now + timedelta(seconds=10))
        assert hit is not None and hit.content == output.content
        row = await db.fetchone(
            "SELECT hit_count, last_hit_at, model, prompt_version FROM task_result_cache "
            "WHERE cache_key = ?",
            (descriptor.cache_key,),
        )
        assert row["hit_count"] == 1
        assert row["last_hit_at"] is not None
        assert row["model"] == "qwen2.5:3b"
        assert row["prompt_version"] == WORKER_PROMPT_VERSION

        with_memory = _descriptor(memory_notes=("太阳能可再生",))
        assert with_memory.cache_key == descriptor.cache_key
        assert await cache.get(with_memory, now=now + timedelta(seconds=11)) is not None
        assert await cache.get(
            _descriptor(memory_notes=("无关的新共享记忆",)), now=now + timedelta(seconds=12)
        ) is None

        assert await cache.get(descriptor, now=now + timedelta(seconds=61)) is None
        assert await cache.get(descriptor, now=now) is None
    finally:
        await db.close()


async def test_unsafe_result_is_not_cached(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    db = Database(":memory:")
    await db.initialize()
    try:
        cache = TaskResultCache(settings, db)
        output = WorkerOutput(summary="摘要", content="密码是 hunter2", memory_notes=[])
        assert await cache.put(_descriptor(), output) is False
        assert await cache.get(_descriptor()) is None
    finally:
        await db.close()


def _upstream_artifact(tmp_path: Path) -> Artifact:
    content = "# 成果\n\n" + "\n\n".join(
        f"## 章节 {index}\n\n这是章节 {index} 的详细内容。" + ("细节" * 300)
        for index in range(1, 8)
    )
    return Artifact(
        goal_id="g_demo",
        task_id="tsk_upstream",
        run_id="run_upstream",
        kind=ArtifactKind.TASK_OUTPUT,
        status=ArtifactStatus.ACCEPTED,
        title="上游成果",
        summary="上游成果摘要：包含七个章节的关键结论。",
        content=content,
    )


def test_summary_first_context_compacts_large_upstream_artifact(tmp_path: Path) -> None:
    goal = Goal(prompt="说明太阳能优势", title="说明太阳能")
    task = Task(
        goal_id=goal.id,
        title="写结论",
        description="基于上游成果写结论",
        acceptance_criteria=["写出结论"],
    )
    artifact = _upstream_artifact(tmp_path)
    messages = build_worker_messages(
        goal,
        task,
        upstream_artifacts=[artifact],
        summary_first=True,
        upstream_max_total_chars=2500,
        upstream_per_artifact_chars=2000,
        upstream_small_content_chars=500,
    )
    user = messages[1].content or ""
    assert "摘要：上游成果摘要" in user
    assert "内容索引：" in user
    assert "章节 1" in user
    assert "<upstream_excerpt>" in user
    assert len(user) < len(artifact.content)
    # The full 2k+ details must not be sent when only the summary/excerpt is needed.
    assert user.count("细节") < artifact.content.count("细节")


async def test_shared_artifact_file_and_index_are_materialized(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    artifact = _upstream_artifact(tmp_path)
    relative = await materialize_shared_artifact(settings, artifact)
    assert relative == f"shared/artifacts/{artifact.id}.md"
    path = settings.workspaces_dir / artifact.goal_id / relative
    assert path.is_file()
    assert path.read_text(encoding="utf-8") == artifact.content
    assert path.with_suffix(".json").is_file()
