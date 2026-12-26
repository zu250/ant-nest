"""Example validator plugin: reject unfinished placeholder markers in artifacts."""

from __future__ import annotations

from ant_nest.plugins import PluginAPI, ValidationContext
from ant_nest.schemas import (
    PluginCapability,
    PluginManifest,
    ValidationIssue,
    ValidationResult,
)

manifest = PluginManifest(
    id="placeholder_validator",
    name="Placeholder Validator",
    version="1.0.0",
    description="拒绝包含 TODO/TBD 等占位标记的任务产物",
    capabilities=[PluginCapability.VALIDATOR],
)

_MARKERS = ("TODO", "TBD", "PLACEHOLDER", "待补充")


def no_placeholders(context: ValidationContext) -> ValidationResult:
    content = context.artifact.content
    lowered = content.lower()
    found = [marker for marker in _MARKERS if marker.lower() in lowered]
    if found:
        return ValidationResult(
            approved=False,
            score=20,
            issues=[
                ValidationIssue(
                    code="placeholder_detected",
                    message=f"产物中包含占位标记：{', '.join(found)}",
                )
            ],
            feedback="请移除占位标记并给出完整内容后再提交。",
        )
    return ValidationResult(approved=True, score=90, feedback="未发现占位标记")


def register(api: PluginAPI) -> None:
    api.register_validator("no_placeholders", no_placeholders)
