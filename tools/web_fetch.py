from __future__ import annotations

import json
import urllib.request

from . import ToolCapability, ToolDef


def _run(args: dict) -> str:
    req = urllib.request.Request(
        args["url"],
        headers={"User-Agent": "MiniCode-Lite/1.0"},
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        content = resp.read()

    # 尝试按 utf-8 解码，失败则回退
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        text = content.decode("latin-1")

    # 截断过长的响应（大于 5000 字符）
    if len(text) > 5000:
        text = text[:5000] + f"\n... (truncated, total {len(text)} chars)"

    return text


tool = ToolDef(
    name="web_fetch",
    description="Fetch and return the text content of a URL. Timeout is 15 seconds. Response is truncated at 5000 characters.",
    input_schema={
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "URL to fetch",
            }
        },
        "required": ["url"],
    },
    run=_run,
    capability=ToolCapability.READ_ONLY,
)
