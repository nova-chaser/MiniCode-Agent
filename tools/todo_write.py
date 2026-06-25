"""Todo tracking tool — manage structured task lists for complex work."""

from __future__ import annotations

import time
from typing import Any

from . import ToolCapability, ToolDef

# In-memory task store (per-session)
_tasks: list[dict[str, Any]] = []
_next_id = 0


def _run(args: dict[str, Any]) -> str:
    global _tasks, _next_id

    todos = args.get("todos")
    if not isinstance(todos, list):
        return "Error: 'todos' must be a list of task objects."

    new_tasks: list[dict[str, Any]] = []
    for item in todos:
        if not isinstance(item, dict):
            return "Error: each todo item must be an object with 'content' and 'status'."
        content = item.get("content", "")
        status = item.get("status", "pending")
        if status not in ("pending", "in_progress", "completed"):
            return "Error: status must be 'pending', 'in_progress', or 'completed'."
        if not content.strip():
            return "Error: each todo item must have a non-empty 'content'."

        # Match existing task by content
        existing = None
        for t in _tasks:
            if t["content"] == content:
                existing = t
                break

        if existing is not None:
            existing["status"] = status
            if status == "completed" and existing.get("completed_at") is None:
                existing["completed_at"] = time.time()
            new_tasks.append(existing)
        else:
            _next_id += 1
            task: dict[str, Any] = {
                "id": _next_id,
                "content": content,
                "status": status,
                "created_at": time.time(),
                "completed_at": time.time() if status == "completed" else None,
            }
            _tasks.append(task)
            new_tasks.append(task)

    # Format output
    lines = ["Task list:", ""]
    status_order = {"in_progress": 0, "pending": 1, "completed": 2}
    sorted_tasks = sorted(new_tasks, key=lambda x: status_order.get(x["status"], 3))

    for t in sorted_tasks:
        icon = {"pending": "[ ]", "in_progress": "[~]", "completed": "[x]"}.get(t["status"], "[?]")
        lines.append(f"  {icon} #{t['id']} [{t['status']}] {t['content']}")

    counts = {"pending": 0, "in_progress": 0, "completed": 0}
    for t in _tasks:
        counts[t["status"]] = counts.get(t["status"], 0) + 1
    lines.append(
        f"\n  Total: {len(_tasks)} ({counts['completed']} done, "
        f"{counts['in_progress']} active, {counts['pending']} pending)"
    )
    return "\n".join(lines)


tool = ToolDef(
    name="todo_write",
    description=(
        "Create and manage a structured task list for your current coding session. "
        "Use this to track progress on complex multi-step tasks. "
        "Tasks are matched by 'content' string — updating the same content reuses the task. "
        "Each item must have: 'content' (description), 'status' (pending/in_progress/completed)."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "todos": {
                "type": "array",
                "description": "List of todo items with content and status",
                "items": {
                    "type": "object",
                    "properties": {
                        "content": {"type": "string", "description": "Task description"},
                        "status": {
                            "type": "string",
                            "enum": ["pending", "in_progress", "completed"],
                            "description": "Task status",
                        },
                    },
                    "required": ["content", "status"],
                },
            },
        },
        "required": ["todos"],
    },
    run=_run,
    capability=ToolCapability.CONCURRENCY_SAFE,
)
