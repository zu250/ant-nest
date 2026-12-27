"""Deterministic local merge of already-accepted task artifacts."""

from __future__ import annotations

from collections.abc import Sequence

from ant_nest.schemas import Artifact, Goal, Task


def merge_accepted_artifacts(
    goal: Goal, tasks: Sequence[Task], artifacts: Sequence[Artifact]
) -> str:
    """Return one Markdown deliverable without an extra cloud synthesis call."""
    if not artifacts:
        raise ValueError("没有可合并的已验收成果")
    by_task = {artifact.task_id: artifact for artifact in artifacts if artifact.task_id}
    # If the plan has a final integration task that depends on earlier tasks,
    # its artifact already incorporates them. Merging earlier leaves too would
    # duplicate whole sections (and contradict the DAG semantics).
    depended_on = {dep for task in tasks for dep in task.depends_on}
    sinks = [
        task for task in tasks
        if task.id in by_task and task.id not in depended_on
    ]
    selected = sinks or [task for task in tasks if task.id in by_task]
    sections: list[str] = []
    for task in selected:
        artifact = by_task.get(task.id)
        if artifact is None:
            continue
        body = artifact.content.strip()
        if not body:
            continue
        label = f"{task.plan_key} / {task.title}" if task.plan_key else task.title
        sections.append(f"## {label}\n\n{body}")
    if not sections:
        # Fall back to artifact order if the task rows are unavailable (e.g.
        # resumed partial state); preserve every accepted body exactly once.
        for artifact in artifacts:
            if artifact.content.strip():
                sections.append(f"## {artifact.title}\n\n{artifact.content.strip()}")
    if not sections:
        raise ValueError("已验收成果为空")
    if len(sections) == 1:
        body = sections[0].split("\n\n", 1)[1] if "\n\n" in sections[0] else sections[0]
        return body.strip()
    return f"# {goal.title}\n\n" + "\n\n---\n\n".join(sections) + "\n"


__all__ = ["merge_accepted_artifacts"]
