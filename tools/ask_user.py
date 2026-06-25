"""Ask user tool — pause agent loop and get user input."""

from __future__ import annotations

from typing import Any

from ..core_types import ToolResult
from . import ToolCapability, ToolDef


def _run(args: dict[str, Any]) -> ToolResult:
    question = args.get("question", "").strip()
    if not question:
        return ToolResult(success=False, output="Error: 'question' is required.", tool_name="ask_user")
    return ToolResult(success=True, output=question, tool_name="ask_user", await_user=True)


tool = ToolDef(
    name="ask_user",
    description=(
        "Pause the turn and ask the user a question. "
        "Use this when you need clarification, need to choose between options, "
        "or need the user to confirm an approach before proceeding."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "The question to display to the user.",
            },
        },
        "required": ["question"],
    },
    run=_run,
    capability=ToolCapability.CONCURRENCY_SAFE,
)
