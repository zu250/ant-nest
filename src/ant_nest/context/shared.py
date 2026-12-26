"""Small helpers for the shared task space and large-artifact references."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from ant_nest.config import Settings
from ant_nest.schemas import Artifact


def shared_artifact_relpath(artifact_id: str) -> str:
    return f"shared/artifacts/{artifact_id}.md"


def content_index(text: str, *, max_items: int = 12) -> list[str]:
    """Extract headings, falling back to a few opening paragraphs."""
    items: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip()
            if title:
                entry = " ".join(title.split())[:120]
                if entry not in items:
                    items.append(entry)
                    if len(items) >= max_items:
                        return items
    if items:
        return items
    for paragraph in text.split("\n\n"):
        compact = " ".join(paragraph.split())
        if compact:
            entry = compact[:120]
            if entry not in items:
                items.append(entry)
                if len(items) >= 3:
                    break
    return items


async def materialize_shared_artifact(settings: Settings, artifact: Artifact) -> str | None:
    """Write an accepted artifact once to ``workspaces/<goal>/shared/artifacts``."""
    if not settings.shared_artifact_files_enabled:
        return None
    relative = shared_artifact_relpath(artifact.id)
    path = settings.workspaces_dir / artifact.goal_id / relative

    def _write() -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(artifact.content, encoding="utf-8")
        sidecar = path.with_suffix(".json")
        sidecar.write_text(
            json.dumps(
                {
                    "artifact_id": artifact.id,
                    "title": artifact.title,
                    "summary": artifact.summary,
                    "sha256": artifact.sha256,
                    "index": content_index(artifact.content),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    await asyncio.to_thread(_write)
    return relative


def existing_workspace_path(
    settings: Settings, goal_id: str, artifact: Artifact
) -> str | None:
    if not settings.shared_artifact_files_enabled:
        return None
    relative = shared_artifact_relpath(artifact.id)
    path = settings.workspaces_dir / goal_id / relative
    return relative if path.is_file() else None


__all__ = [
    "content_index",
    "existing_workspace_path",
    "materialize_shared_artifact",
    "shared_artifact_relpath",
]
