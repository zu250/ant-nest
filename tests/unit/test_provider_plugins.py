"""Tests for provider plugins, config validation and CLI integration."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from pydantic import ValidationError

from ant_nest.cli import main
from ant_nest.config import Settings, load_settings
from ant_nest.errors import PluginError
from ant_nest.plugins import PluginManager
from ant_nest.providers import ChatProvider
from ant_nest.storage import Database, GoalRepository, LLMCallRepository

ROOT = Path(__file__).resolve().parents[2]

_PROVIDER_HEADER = '''from __future__ import annotations
from ant_nest.plugins import PluginAPI
from ant_nest.providers.base import ChatProvider
from ant_nest.schemas import PluginCapability, PluginManifest

manifest = PluginManifest(id="__PLUGIN_ID__", name="Provider Plugin", version="1.0.0", capabilities=__CAPS__)
'''


def _settings(tmp_path: Path, **overrides: object) -> Settings:
    data: dict[str, object] = {
        "data_dir": tmp_path / "data",
        "enabled_plugins": [],
        "plugin_dirs": [],
    }
    data.update(overrides)
    return Settings(_env_file=None, **data)


def _write_plugin(
    directory: Path,
    plugin_id: str,
    body: str,
    *,
    capabilities: str = "[PluginCapability.PROVIDER]",
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    source = (
        _PROVIDER_HEADER.replace("__PLUGIN_ID__", plugin_id).replace("__CAPS__", capabilities)
        + "\n"
        + body
    )
    path = directory / f"{plugin_id}.py"
    path.write_text(source, encoding="utf-8")
    return path


def _manager_with_provider(tmp_path: Path, plugin_id: str, provider_name: str | None = None) -> PluginManager:
    plugin_dir = tmp_path / "plugins"
    actual_name = provider_name or plugin_id
    _write_plugin(
        plugin_dir,
        plugin_id,
        f'''
class DemoProvider(ChatProvider):
    name = "{actual_name}"

    async def complete(self, request):
        raise NotImplementedError

def factory(settings):
    return DemoProvider()

def register(api: PluginAPI) -> None:
    api.register_provider("{actual_name}", factory)
''',
    )
    return PluginManager.from_settings(
        _settings(tmp_path, enabled_plugins=[plugin_id], plugin_dirs=[plugin_dir])
    )


def test_provider_config_defaults_and_validation(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    assert settings.queen_provider == "deepseek"
    assert settings.cloud_worker_provider == "deepseek"
    overridden = _settings(
        tmp_path,
        queen_provider="  Custom_Provider ",
        cloud_worker_provider="ollama",
    )
    assert overridden.queen_provider == "custom_provider"
    assert overridden.cloud_worker_provider == "ollama"
    assert overridden.public_summary()["queen_provider"] == "custom_provider"
    assert overridden.public_summary()["cloud_worker_provider"] == "ollama"
    for invalid in ("", "1bad", "has space", "../bad"):
        with pytest.raises(ValidationError):
            _settings(tmp_path, queen_provider=invalid)


async def test_provider_plugin_registration_and_factory_validation(tmp_path: Path) -> None:
    manager = _manager_with_provider(tmp_path, "demo_provider")
    assert [provider.name for provider in manager.providers] == ["demo_provider"]
    settings = _settings(
        tmp_path, enabled_plugins=["demo_provider"], plugin_dirs=[tmp_path / "plugins"]
    )
    provider = manager.create_provider("demo_provider", settings)
    assert isinstance(provider, ChatProvider) and provider.name == "demo_provider"
    await provider.aclose()

    with pytest.raises(PluginError, match="未知的 Provider 插件"):
        manager.create_provider("missing_provider", settings)

    plugin_dir = tmp_path / "plugins"
    _write_plugin(
        plugin_dir,
        "fake_result",
        '''
class NotAProvider:
    name = "fake_result"

def factory(settings):
    return NotAProvider()

def register(api: PluginAPI) -> None:
    api.register_provider("fake_result", factory)
''',
    )
    bad_manager = PluginManager.from_settings(
        _settings(tmp_path, enabled_plugins=["fake_result"], plugin_dirs=[plugin_dir])
    )
    with pytest.raises(PluginError, match="必须返回 ChatProvider"):
        bad_manager.create_provider("fake_result", settings)

    _write_plugin(
        plugin_dir,
        "wrong_name",
        '''
class WrongProvider(ChatProvider):
    name = "different_name"

    async def complete(self, request):
        raise NotImplementedError

def factory(settings):
    return WrongProvider()

def register(api: PluginAPI) -> None:
    api.register_provider("wrong_name", factory)
''',
    )
    wrong_manager = PluginManager.from_settings(
        _settings(tmp_path, enabled_plugins=["wrong_name"], plugin_dirs=[plugin_dir])
    )
    with pytest.raises(PluginError, match="不一致"):
        wrong_manager.create_provider("wrong_name", settings)

    _write_plugin(
        plugin_dir,
        "raising_factory",
        '''
def factory(settings):
    raise RuntimeError("factory boom")

def register(api: PluginAPI) -> None:
    api.register_provider("raising_factory", factory)
''',
    )
    raising_manager = PluginManager.from_settings(
        _settings(tmp_path, enabled_plugins=["raising_factory"], plugin_dirs=[plugin_dir])
    )
    with pytest.raises(PluginError, match="factory boom"):
        raising_manager.create_provider("raising_factory", settings)


def test_provider_plugin_loader_rejects_reserved_capability_and_duplicates(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugins"
    _write_plugin(
        plugin_dir,
        "reserved_provider",
        '''
class DemoProvider(ChatProvider):
    name = "deepseek"

    async def complete(self, request):
        raise NotImplementedError

def factory(settings):
    return DemoProvider()

def register(api: PluginAPI) -> None:
    api.register_provider("deepseek", factory)
''',
    )
    with pytest.raises(PluginError, match="内置 Provider"):
        PluginManager.from_settings(
            _settings(tmp_path, enabled_plugins=["reserved_provider"], plugin_dirs=[plugin_dir])
        )

    _write_plugin(
        plugin_dir,
        "no_capability",
        '''
class DemoProvider(ChatProvider):
    name = "no_capability"

    async def complete(self, request):
        raise NotImplementedError

def factory(settings):
    return DemoProvider()

def register(api: PluginAPI) -> None:
    api.register_provider("no_capability", factory)
''',
        capabilities="[]",
    )
    with pytest.raises(PluginError, match="未声明 provider"):
        PluginManager.from_settings(
            _settings(tmp_path, enabled_plugins=["no_capability"], plugin_dirs=[plugin_dir])
        )

    duplicate_body = '''
class DemoProvider(ChatProvider):
    name = "same_provider"

    async def complete(self, request):
        raise NotImplementedError

def factory(settings):
    return DemoProvider()

def register(api: PluginAPI) -> None:
    api.register_provider("same_provider", factory)
'''
    _write_plugin(plugin_dir, "dup_one", duplicate_body)
    _write_plugin(plugin_dir, "dup_two", duplicate_body)
    with pytest.raises(PluginError, match="Provider 名称冲突"):
        PluginManager.from_settings(
            _settings(
                tmp_path,
                enabled_plugins=["dup_one", "dup_two"],
                plugin_dirs=[plugin_dir],
            )
        )


_PROVIDER_PLUGIN_SOURCE = '''
from __future__ import annotations
import json
from ant_nest.plugins import PluginAPI
from ant_nest.providers.base import ChatProvider, FinishReason, LLMRequest, LLMResponse
from ant_nest.schemas import PluginCapability, PluginManifest, TokenUsage

manifest = PluginManifest(id="fake_provider", name="Fake Provider", version="1.0.0", capabilities=[PluginCapability.PROVIDER])

class FakeProvider(ChatProvider):
    name = "fake_provider"

    async def complete(self, request: LLMRequest) -> LLMResponse:
        system = request.messages[0].content or ""
        if "规划者" in system:
            content = json.dumps({
                "summary": "一步完成",
                "tasks": [{
                    "key": "T1",
                    "title": "说明太阳能优势",
                    "description": "用一句话说明太阳能的优势",
                    "acceptance_criteria": ["提到至少一个优势"],
                    "complexity": 1,
                }],
            }, ensure_ascii=False)
        elif "验收者" in system:
            content = json.dumps({"approved": True, "score": 95, "issues": [], "feedback": "通过验收"}, ensure_ascii=False)
        elif "最终综合者" in system:
            content = "# 最终交付物\\n\\n太阳能清洁且可再生。"
        else:
            content = json.dumps({"summary": "完成", "content": "太阳能清洁且可再生。", "memory_notes": ["太阳能清洁可再生"]}, ensure_ascii=False)
        return LLMResponse(
            provider=self.name,
            model=request.model,
            content=content,
            finish_reason=FinishReason.STOP,
            usage=TokenUsage(input_tokens=10, output_tokens=5),
        )

def factory(settings):
    return FakeProvider()

def register(api: PluginAPI) -> None:
    api.register_provider("fake_provider", factory)
'''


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


def test_cli_run_uses_provider_plugin_without_deepseek_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    (plugin_dir / "fake_provider.py").write_text(_PROVIDER_PLUGIN_SOURCE, encoding="utf-8")
    data_dir = tmp_path / "data"
    env_file = tmp_path / "test.env"
    env_file.write_text(
        "\n".join(
            [
                f"ANT_DATA_DIR={data_dir.as_posix()}",
                f"ANT_PRICING_FILE={(ROOT / 'config' / 'pricing.json').as_posix()}",
                f"ANT_ENABLED_PLUGINS=[\"fake_provider\"]",
                f"ANT_PLUGIN_DIRS=[\"{plugin_dir.as_posix()}\"]",
                "ANT_QUEEN_PROVIDER=fake_provider",
                "ANT_CLOUD_WORKER_PROVIDER=fake_provider",
                "ANT_LOG_TO_CONSOLE=false",
                "ANT_OLLAMA_MODEL_SMALL=",
                "ANT_OLLAMA_MODEL_STRONG=",
                "ANT_ALLOW_CLOUD_WORKERS=true",
                "ANT_MAX_TASKS=4",
                "ANT_SINGLE_TASK_FAST_SYNTHESIS=false",
                "ANT_FAST_PATH_ENABLED=false",
            ]
        ),
        encoding="utf-8",
    )
    settings = load_settings(env_file=str(env_file))
    assert settings.has_deepseek_key is False

    exit_code = main(["--env-file", str(env_file), "run", "用一句话说明太阳能的优势"])
    captured = capsys.readouterr()

    assert exit_code == 0, captured.err
    assert "目标完成" in captured.out
    assert "任务：1/1 完成" in captured.out
    finals = list((data_dir / "outputs").glob("*/final.md"))
    assert len(finals) == 1
    assert "太阳能清洁且可再生" in finals[0].read_text(encoding="utf-8")
    status, providers, call_count = asyncio.run(_read_goal_and_calls(settings))
    assert status == "completed"
    assert call_count == 4
    assert providers == ["fake_provider"] * 4
