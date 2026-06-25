from __future__ import annotations

import json
from pathlib import Path

from . import ToolCapability, ToolDef
from ..snapshots import SnapshotStore


def _run(args: dict) -> str:
    action = args.get("action", "list")
    store = SnapshotStore(Path.cwd())

    if action == "list":
        return json.dumps(store.list(limit=int(args.get("limit", 20))), ensure_ascii=False, indent=2)

    if action == "rollback":
        result = store.rollback(args.get("snapshot_id", "latest"))
        return json.dumps(result, ensure_ascii=False, indent=2)

    return f"Error: unknown rollback action {action!r}"


tool = ToolDef(
    name="rollback",
    description=(
        "List file snapshots or rollback a previous write_file change. "
        "Use this when a write was wrong, tests failed, or the user asks to revert."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["list", "rollback"],
                "description": "Rollback operation",
            },
            "snapshot_id": {
                "type": "string",
                "description": "Snapshot id to rollback, or 'latest'",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum snapshots to list",
            },
        },
        "required": ["action"],
    },
    run=_run,
    capability=ToolCapability.DESTRUCTIVE,
)
