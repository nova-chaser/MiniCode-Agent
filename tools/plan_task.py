"""Plan task tool — generate a step-by-step execution plan.

The LLM calls this when a task is complex enough to warrant structured planning.
The tool asks the model to produce a JSON plan, validates it, and returns a
formatted checklist the agent follows within the normal conversation loop.
"""

from __future__ import annotations

from typing import Any

from . import ToolCapability, ToolDef

_adapter: Any = None
_tools_schema: list[dict] = []


def setup(adapter: Any, tools_schema: list[dict]) -> None:
    """Inject adapter and tools schema. Called once per agent invocation."""
    global _adapter, _tools_schema
    _adapter = adapter
    _tools_schema = tools_schema


def _run(args: dict[str, Any]) -> str:
    from ..pipeline import generate_plan

    task = args.get("task", "").strip()
    if not task:
        return "Error: 'task' is required."

    if _adapter is None:
        return "Error: plan_task not initialized (missing adapter)."

    return generate_plan(_adapter, _tools_schema, task)


tool = ToolDef(
    name="plan_task",
    description=(
        "Generate a structured execution plan for a complex task. "
        "Use this when the user's request involves multiple steps, "
        "file operations, or dependencies between actions. "
        "The plan is a checklist — follow it step by step, calling "
        "other tools for each step the same as you normally would. "
        "Provide 'task' with a concise description of what needs to be done."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "task": {
                "type": "string",
                "description": "Clear description of the complex task to plan.",
            },
        },
        "required": ["task"],
    },
    run=_run,
    capability=ToolCapability.CONCURRENCY_SAFE,
)
