from __future__ import annotations

import json
from pathlib import Path

from . import ToolCapability, ToolDef
from ..memory.code_graph import CodeGraphIndexer, CodeGraphStore


def _workspace() -> Path:
    return Path.cwd().resolve()


def _run(args: dict) -> str:
    action = args.get("action", "search")
    query = args.get("query", "")
    limit = int(args.get("limit", 12))
    force = bool(args.get("force", False))
    workspace = _workspace()

    # Lazy index: queries make sure the graph is current enough without a manual command.
    indexer = CodeGraphIndexer(workspace)
    if action in {"index", "stats"}:
        stats = indexer.index_workspace(limit=args.get("index_limit"), force=force)
        return json.dumps(stats, ensure_ascii=False, indent=2)

    indexer.index_workspace(limit=args.get("index_limit"), force=force)
    store = CodeGraphStore(workspace)

    if action == "search":
        result = store.search(query, limit=limit)
    elif action == "symbol":
        result = store.symbol(query, limit=limit)
    elif action == "related_files":
        result = store.related_files(query, limit=limit)
    elif action == "impact":
        result = store.impact(query, limit=limit)
    elif action == "outline":
        result = store.outline(args.get("path") or query, limit=limit)
    elif action == "callers":
        result = store.callers(query, limit=limit)
    elif action == "callees":
        result = store.callees(query, limit=limit)
    else:
        return f"Error: unknown codegraph action {action!r}"

    return json.dumps(result, ensure_ascii=False, indent=2)


tool = ToolDef(
    name="codegraph",
    description=(
        "Query the AST-based CodeGraph for Python code structure. Use this before broad "
        "file searches when you need symbols, impact analysis, related files, callers, or callees. "
        "Use action='impact' before editing a symbol so you can read only the relevant line ranges. "
        "The graph is indexed lazily from the current workspace."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": [
                    "search",
                    "symbol",
                    "related_files",
                    "impact",
                    "outline",
                    "callers",
                    "callees",
                    "index",
                    "stats",
                ],
                "description": "CodeGraph operation to run",
            },
            "query": {
                "type": "string",
                "description": "Symbol name, function name, class name, or concept to search for",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of results",
            },
            "path": {
                "type": "string",
                "description": "File path for outline queries",
            },
            "index_limit": {
                "type": "integer",
                "description": "Optional cap on files indexed during this call",
            },
            "force": {
                "type": "boolean",
                "description": "Force re-indexing even if file hashes did not change",
            },
        },
        "required": ["action"],
    },
    run=_run,
    capability=ToolCapability.READ_ONLY,
)
