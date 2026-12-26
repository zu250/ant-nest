"""Example read-only ANT NEST plugin: read a text file inside the goal workspace."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from ant_nest.plugins import PluginAPI, ToolContext
from ant_nest.schemas import (
    PluginCapability,
    PluginManifest,
    ToolRisk,
    ToolSpec,
)

MAX_READ_BYTES = 20000

manifest = PluginManifest(
    id="workspace_reader",
    name="Workspace Reader",
    version="1.0.0",
    description="只读访问目标工作区内的文本文件",
    capabilities=[PluginCapability.TOOL],
)


async def read_workspace_file(
    arguments: dict[str, Any], context: ToolContext
) -> dict[str, Any]:
    path_value = arguments.get("path")
    if not isinstance(path_value, str) or not path_value.strip():
        raise ValueError("path 必须是非空字符串")
    if Path(path_value).is_absolute():
        raise ValueError("path 必须是工作区内的相对路径")
    root = context.workspace_dir.resolve()
    candidate = (root / path_value).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError("path 不能离开目标工作区") from exc
    if not candidate.is_file():
        raise FileNotFoundError(f"工作区中不存在文件：{path_value}")
    data = await asyncio.to_thread(candidate.read_bytes)
    truncated = len(data) > MAX_READ_BYTES
    text = data[:MAX_READ_BYTES].decode("utf-8", errors="replace")
    return {"path": path_value, "content": text, "truncated": truncated}


def register(api: PluginAPI) -> None:
    api.register_tool(
        ToolSpec(
            name="read_workspace_file",
            description="读取目标工作区内的相对路径文本文件，返回内容（最多 20000 字节）。",
            parameters_schema={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "相对工作区根目录的文件路径",
                    }
                },
                "required": ["path"],
                "additionalProperties": False,
            },
            risk=ToolRisk.READ_ONLY,
        ),
        read_workspace_file,
    )
