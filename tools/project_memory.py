from __future__ import annotations

from pathlib import Path

from . import ToolCapability, ToolDef
from ..memory.project_memory import ProjectMemory


def _run(args: dict) -> str:
    action = args.get("action", "read")
    memory = ProjectMemory(Path.cwd())

    if action == "read":
        return memory.read()

    if action == "append":
        text = str(args.get("text", "")).strip()
        if not text:
            return "Error: text is required for append"
        changed = memory.append_fact(text)
        if not changed:
            return "Project memory already contains this fact or the fact was empty."
        return f"Appended project memory to {memory.path}"

    if action == "search":
        query = str(args.get("query", ""))
        lines = memory.relevant_lines(query, limit=int(args.get("limit", 8)))
        return "\n".join(lines) if lines else "No matching project memory."

    return f"Error: unknown project_memory action {action!r}"


tool = ToolDef(
    name="project_memory",
    description=(
        "Read or update repository-scoped project memory: architecture decisions, "
        "business rules, conventions, and stable facts that should travel with the project."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["read", "append", "search"],
                "description": "Project memory operation",
            },
            "text": {
                "type": "string",
                "description": "Text to append when action is append",
            },
            "query": {
                "type": "string",
                "description": "Search query when action is search",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum search results",
            },
        },
        "required": ["action"],
    },
    run=_run,
    capability=ToolCapability.DESTRUCTIVE,
)
