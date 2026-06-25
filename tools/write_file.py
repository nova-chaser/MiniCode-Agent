from __future__ import annotations

from pathlib import Path

from . import ToolCapability, ToolDef


def _run(args: dict) -> str:
    path = Path(args["path"])
    try:
        from ..snapshots import SnapshotStore

        snap = SnapshotStore(Path.cwd()).snapshot_file(path, reason="write_file")
    except Exception:
        snap = None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(args["content"], encoding="utf-8")
    if path.suffix == ".py":
        try:
            from ..memory.code_graph import index_python_file

            index_python_file(path, Path.cwd())
        except Exception:
            pass
    suffix = f" Snapshot: {snap.id}" if snap else ""
    return f"Successfully wrote {len(args['content'])} bytes to {path}.{suffix}"


tool = ToolDef(
    name="write_file",
    description="Write content to a file at the given path. Creates parent directories if needed.",
    input_schema={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Absolute or relative path to the file",
            },
            "content": {
                "type": "string",
                "description": "Content to write to the file",
            },
        },
        "required": ["path", "content"],
    },
    run=_run,
    capability=ToolCapability.DESTRUCTIVE,
)
