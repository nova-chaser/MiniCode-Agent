from __future__ import annotations

from pathlib import Path

from . import ToolCapability, ToolDef


def _run(args: dict) -> str:
    path = args["path"]
    file_path = Path(path)
    content = file_path.read_text(encoding="utf-8")
    if file_path.suffix == ".py":
        try:
            from ..memory.code_graph import index_python_file

            index_python_file(file_path, Path.cwd())
        except Exception:
            pass

    start_line = args.get("start_line")
    end_line = args.get("end_line")
    if start_line is None and end_line is None:
        return content

    lines = content.splitlines()
    start = max(1, int(start_line or 1))
    end = min(len(lines), int(end_line or len(lines)))
    if start > end:
        return f"Error: invalid line range {start}-{end} for {path}"

    width = len(str(end))
    excerpt = [
        f"{line_no:>{width}} | {lines[line_no - 1]}"
        for line_no in range(start, end + 1)
    ]
    return (
        f"[{path}:{start}-{end} of {len(lines)} lines]\n"
        + "\n".join(excerpt)
    )


tool = ToolDef(
    name="read_file",
    description=(
        "Read a file as text. Prefer start_line/end_line when CodeGraph provides a relevant "
        "symbol range, instead of reading a large file fully."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Absolute or relative path to the file",
            },
            "start_line": {
                "type": "integer",
                "description": "Optional 1-based start line for a partial read",
            },
            "end_line": {
                "type": "integer",
                "description": "Optional 1-based end line for a partial read",
            },
        },
        "required": ["path"],
    },
    run=_run,
    capability=ToolCapability.READ_ONLY,
)
