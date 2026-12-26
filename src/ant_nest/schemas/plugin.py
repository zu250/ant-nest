"""Plugin manifest and tool descriptor schemas for the unified plugin API."""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal

from pydantic import Field, StringConstraints, field_validator

from ant_nest.schemas.common import (
    AntModel,
    DescriptionText,
    NameText,
    dedupe_in_order,
)
from ant_nest.schemas.enums import PluginCapability, ToolRisk

PLUGIN_API_VERSION = 1
PLUGIN_ID_PATTERN = r"^[a-z][a-z0-9_-]{1,63}$"
TOOL_NAME_PATTERN = r"^[A-Za-z][A-Za-z0-9_-]{0,63}$"
MAX_TOOL_SCHEMA_BYTES = 20_000

PluginId = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=2,
        max_length=64,
        pattern=PLUGIN_ID_PATTERN,
    ),
]
PluginVersion = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=32)
]
ToolName = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=64,
        pattern=TOOL_NAME_PATTERN,
    ),
]


class PluginManifest(AntModel):
    """Declarative identity/version block every plugin must expose.

    ``api_version`` is pinned to ``1`` so future breaking API changes cannot be
    loaded silently by an older engine.
    """

    id: PluginId
    name: NameText
    version: PluginVersion
    api_version: Literal[1] = 1
    description: DescriptionText = ""
    capabilities: list[PluginCapability] = Field(default_factory=list, max_length=3)

    @field_validator("capabilities")
    @classmethod
    def _unique_capabilities(cls, values: list[PluginCapability]) -> list[PluginCapability]:
        return dedupe_in_order(values)


class ToolSpec(AntModel):
    """Metadata for one plugin-provided tool exposed to the model and policy layer.

    ``parameters_schema`` must be a JSON-serialisable JSON Schema object; its
    size is bounded to keep prompts and request bodies under control.
    """

    name: ToolName
    description: DescriptionText
    parameters_schema: dict[str, Any]
    risk: ToolRisk = ToolRisk.READ_ONLY

    @field_validator("parameters_schema")
    @classmethod
    def _check_parameters_schema(cls, value: dict[str, Any]) -> dict[str, Any]:
        if value.get("type") != "object":
            raise ValueError("parameters_schema 顶层 type 必须为 object")
        try:
            encoded = json.dumps(value, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"parameters_schema 必须是可 JSON 序列化的对象: {exc}") from exc
        if len(encoded.encode("utf-8")) > MAX_TOOL_SCHEMA_BYTES:
            raise ValueError(
                f"parameters_schema 序列化后不能超过 {MAX_TOOL_SCHEMA_BYTES} 字节"
            )
        return value
