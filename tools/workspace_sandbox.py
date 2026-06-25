from __future__ import annotations

import json
from pathlib import Path

from . import ToolCapability, ToolDef
from ..workspace_sandbox import WorkspaceSandbox


def _run(args: dict) -> str:
    action = args.get("action", "list")
    sandbox = WorkspaceSandbox(Path.cwd())

    if action == "create":
        result = sandbox.create(label=args.get("label", ""))
    elif action == "list":
        result = sandbox.list(limit=int(args.get("limit", 20)))
    elif action == "read_file":
        result = sandbox.read_file(
            args["sandbox_id"],
            args["path"],
            start_line=args.get("start_line"),
            end_line=args.get("end_line"),
        )
        return result
    elif action == "write_file":
        result = sandbox.write_file(args["sandbox_id"], args["path"], args.get("content", ""))
    elif action == "run_command":
        result = sandbox.run_command(
            args["sandbox_id"],
            args["command"],
            timeout=int(args.get("timeout", 30)),
        )
    elif action == "diff":
        result = sandbox.diff(args["sandbox_id"], limit=int(args.get("limit", 80)))
    elif action == "apply":
        result = sandbox.apply(args["sandbox_id"])
    elif action == "discard":
        result = sandbox.discard(args["sandbox_id"])
    else:
        return f"Error: unknown workspace_sandbox action {action!r}"

    return json.dumps(result, ensure_ascii=False, indent=2)


tool = ToolDef(
    name="workspace_sandbox",
    description=(
        "Create and operate on an isolated workspace copy. Use this for risky edits or "
        "test runs: create a sandbox, write/run there, inspect diff, then apply or discard."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": [
                    "create",
                    "list",
                    "read_file",
                    "write_file",
                    "run_command",
                    "diff",
                    "apply",
                    "discard",
                ],
            },
            "sandbox_id": {"type": "string"},
            "label": {"type": "string"},
            "path": {"type": "string"},
            "content": {"type": "string"},
            "command": {"type": "string"},
            "start_line": {"type": "integer"},
            "end_line": {"type": "integer"},
            "timeout": {"type": "integer"},
            "limit": {"type": "integer"},
        },
        "required": ["action"],
    },
    run=_run,
    capability=ToolCapability.DESTRUCTIVE,
)
