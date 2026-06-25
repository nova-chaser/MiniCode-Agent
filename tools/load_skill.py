"""Load skill tool — fetch full SKILL.md content on demand."""

from __future__ import annotations

from typing import Any

from . import ToolCapability, ToolDef

_workspace: str = "."


def setup(workspace: str) -> None:
    """Set the workspace directory for skill discovery."""
    global _workspace
    _workspace = workspace


def _run(args: dict[str, Any]) -> str:
    from ..skills import load_skill

    name = args.get("name", "").strip()
    if not name:
        return "Error: 'name' is required."
    content, err = load_skill(_workspace, name)
    if content is None:
        return err
    return content


tool = ToolDef(
    name="load_skill",
    description="Load a local skill's full instructions (SKILL.md) by name.",
    input_schema={
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Name of the skill to load.",
            },
        },
        "required": ["name"],
    },
    run=_run,
    capability=ToolCapability.READ_ONLY,
)
