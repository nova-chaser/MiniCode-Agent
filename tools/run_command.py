from __future__ import annotations

import locale
import subprocess

from . import ToolDef


def _decode(data: bytes) -> str:
    """尝试多种编码解码子进程输出"""
    for enc in ["utf-8", locale.getpreferredencoding(), "gbk", "latin-1"]:
        try:
            return data.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("utf-8", errors="replace")


def _run(args: dict) -> str:
    result = subprocess.run(
        args["command"],
        shell=True,
        capture_output=True,
        text=False,
        timeout=30,
    )
    stdout = _decode(result.stdout) if result.stdout else ""
    stderr = _decode(result.stderr) if result.stderr else ""
    output = stdout
    if stderr:
        output += "\n" + stderr
    return output.strip()


tool = ToolDef(
    name="run_command",
    description="Run a shell command and return its output. Timeout is 30 seconds.",
    input_schema={
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "Shell command to execute",
            }
        },
        "required": ["command"],
    },
    run=_run,
)
