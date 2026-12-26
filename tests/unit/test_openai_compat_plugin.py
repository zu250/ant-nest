"""Tests for the bundled OpenAI-compatible provider plugin."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from ant_nest.cli import main
from ant_nest.config import Settings, load_settings
from ant_nest.errors import PluginError
from ant_nest.plugins import PluginManager
from ant_nest.providers import (
    ChatMessage,
    LLMRequest,
    MessageRole,
    ResponseFormat,
    ToolDefinition,
)
from ant_nest.storage import Database, GoalRepository, LLMCallRepository

ROOT = Path(__file__).resolve().parents[2]


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802 - stdlib callback name
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            body = {"_raw": raw.decode("utf-8", "replace")}
        record = {
            "path": self.path,
            "headers": {key.lower(): value for key, value in self.headers.items()},
            "body": body,
        }
        server = self.server
        server.records.append(record)  # type: ignore[attr-defined]
        status, payload = server.responder(record)  # type: ignore[attr-defined]
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return None


@contextmanager
def _mock_server(
    responder: Callable[[dict[str, Any]], tuple[int, dict[str, Any]]]
) -> Iterator[tuple[Any, str]]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.records = []  # type: ignore[attr-defined]
    server.responder = responder  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _completion(
    content: str | None,
    *,
    model: str = "test-model",
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str = "stop",
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-test",
        "model": model,
        "choices": [{"message": message, "finish_reason": finish_reason}],
        "usage": usage or {"prompt_tokens": 10, "completion_tokens": 5},
    }


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        plugin_dirs=[ROOT / "plugins"],
        enabled_plugins=["openai_compatible"],
    )


async def test_openai_compat_provider_payload_tools_and_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def responder(record: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return 200, _completion(
            None,
            model="deepseek-flash",
            finish_reason="tool_calls",
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "echo", "arguments": '{"text": "hi"}'},
                }
            ],
            usage={
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "prompt_tokens_details": {"cached_tokens": 3},
                "completion_tokens_details": {"reasoning_tokens": 2},
            },
        )

    with _mock_server(responder) as (server, base_url):
        monkeypatch.setenv("ANT_PLUGIN_OPENAI_BASE_URL", base_url)
        monkeypatch.setenv("ANT_PLUGIN_OPENAI_API_KEY", "sk-plugin-test")
        manager = PluginManager.from_settings(_settings(tmp_path))
        provider = manager.create_provider("openai_compat", _settings(tmp_path))
        request = LLMRequest(
            model="deepseek-flash",
            messages=[ChatMessage(role=MessageRole.USER, content="hello")],
            max_tokens=128,
            response_format=ResponseFormat.JSON_OBJECT,
            temperature=0.2,
            top_p=0.9,
            tools=[
                ToolDefinition(
                    name="echo",
                    description="Echo text",
                    parameters={
                        "type": "object",
                        "properties": {"text": {"type": "string"}},
                        "required": ["text"],
                    },
                )
            ],
            tool_choice="auto",
        )
        try:
            response = await provider.complete(request)
        finally:
            await provider.aclose()

        assert provider.name == "openai_compat"
        assert response.provider == "openai_compat"
        assert response.model == "deepseek-flash"
        assert response.content == ""
        assert response.finish_reason.value == "tool_calls"
        assert [(call.id, call.name, call.arguments) for call in response.tool_calls] == [
            ("call_1", "echo", {"text": "hi"})
        ]
        assert response.usage.input_tokens == 10
        assert response.usage.cached_input_tokens == 3
        assert response.usage.output_tokens == 5
        assert response.usage.reasoning_tokens == 2

        assert len(server.records) == 1
        record = server.records[0]
        assert record["path"] == "/v1/chat/completions"
        assert record["headers"]["authorization"] == "Bearer sk-plugin-test"
        body = record["body"]
        assert body["model"] == "deepseek-flash"
        assert body["max_tokens"] == 128
        assert body["stream"] is False
        assert body["response_format"] == {"type": "json_object"}
        assert body["temperature"] == 0.2
        assert body["top_p"] == 0.9
        assert body["tool_choice"] == "auto"
        assert body["tools"][0]["type"] == "function"
        assert body["tools"][0]["function"]["name"] == "echo"
        assert body["messages"] == [{"role": "user", "content": "hello"}]
        assert "thinking" not in body
        assert "json_schema" not in body


def test_openai_compat_plugin_requires_base_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANT_PLUGIN_OPENAI_BASE_URL", raising=False)
    manager = PluginManager.from_settings(_settings(tmp_path))
    with pytest.raises(PluginError, match="ANT_PLUGIN_OPENAI_BASE_URL"):
        manager.create_provider("openai_compat", _settings(tmp_path))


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


def test_cli_run_uses_openai_compat_plugin_from_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("ANT_PLUGIN_OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("ANT_PLUGIN_OPENAI_API_KEY", raising=False)

    def responder(record: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        body = record["body"]
        messages = body.get("messages", [])
        system = messages[0].get("content", "") if messages else ""
        if "规划者" in system:
            content = json.dumps(
                {
                    "summary": "一步完成",
                    "tasks": [
                        {
                            "key": "T1",
                            "title": "说明太阳能优势",
                            "description": "用一句话说明太阳能的优势",
                            "acceptance_criteria": ["提到至少一个优势"],
                            "complexity": 1,
                        }
                    ],
                },
                ensure_ascii=False,
            )
        elif "验收者" in system:
            content = json.dumps(
                {"approved": True, "score": 95, "issues": [], "feedback": "通过验收"},
                ensure_ascii=False,
            )
        elif "最终综合者" in system:
            content = "# 最终交付物\n\n太阳能清洁且可再生。"
        else:
            content = json.dumps(
                {
                    "summary": "完成",
                    "content": "太阳能清洁且可再生。",
                    "memory_notes": ["太阳能清洁可再生"],
                },
                ensure_ascii=False,
            )
        return 200, _completion(content, model=str(body.get("model", "deepseek-flash")))

    with _mock_server(responder) as (server, base_url):
        data_dir = tmp_path / "data"
        env_file = tmp_path / "test.env"
        env_file.write_text(
            "\n".join(
                [
                    f"ANT_DATA_DIR={data_dir.as_posix()}",
                    f"ANT_PRICING_FILE={(ROOT / 'config' / 'pricing.json').as_posix()}",
                    f'ANT_PLUGIN_DIRS=["{(ROOT / "plugins").as_posix()}"]',
                    'ANT_ENABLED_PLUGINS=["openai_compatible"]',
                    "ANT_QUEEN_PROVIDER=openai_compat",
                    "ANT_CLOUD_WORKER_PROVIDER=openai_compat",
                    "ANT_QUEEN_THINKING=false",
                    "ANT_QUEEN_REASONING_EFFORT=none",
                    "ANT_VERIFIER_THINKING=false",
                    "ANT_VERIFIER_REASONING_EFFORT=none",
                    "ANT_CLOUD_WORKER_THINKING=false",
                    "ANT_CLOUD_WORKER_REASONING_EFFORT=none",
                    "ANT_OLLAMA_MODEL_SMALL=",
                    "ANT_OLLAMA_MODEL_STRONG=",
                    "ANT_ALLOW_CLOUD_WORKERS=true",
                    "ANT_MAX_TASKS=4",
                    "ANT_SINGLE_TASK_FAST_SYNTHESIS=false",
                    "ANT_FAST_PATH_ENABLED=false",
                    "ANT_LOG_TO_CONSOLE=false",
                    f"ANT_PLUGIN_OPENAI_BASE_URL={base_url}",
                    "ANT_PLUGIN_OPENAI_API_KEY=sk-plugin-test",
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
        assert providers == ["openai_compat"] * 4

        assert len(server.records) == 4
        assert all(record["path"] == "/v1/chat/completions" for record in server.records)
        assert all(
            record["headers"].get("authorization") == "Bearer sk-plugin-test"
            for record in server.records
        )
        systems = [record["body"]["messages"][0]["content"] for record in server.records]
        assert any("规划者" in system for system in systems)
        assert any("验收者" in system for system in systems)
        assert any("最终综合者" in system for system in systems)
