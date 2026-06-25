from __future__ import annotations

import json
import re
from typing import Any

from . import ToolCapability, ToolDef


def _resolve_path(data: Any, path: str) -> Any:
    """点号路径解析：key.subkey[0].field"""
    if not path:
        return data
    parts = re.split(r"\.|\[", path)
    current = data
    for part in parts:
        part = part.rstrip("]")
        if not part:
            continue
        if isinstance(current, dict):
            current = current.get(part, f"<missing: {part}>")
        elif isinstance(current, (list, tuple)):
            try:
                current = current[int(part)]
            except (IndexError, ValueError):
                return f"<index error: {part}>"
        else:
            return f"<cannot index into {type(current).__name__}>"
    return current


def _get_error_context(text: str, pos: int, window: int = 40) -> str:
    """获取错误位置附近的上下文"""
    start = max(0, pos - window)
    end = min(len(text), pos + window)
    snippet = text[start:end]
    pointer = " " * (pos - start) + "^"
    return f"  {snippet!r}\n  {pointer}"


def _json_validate(text: str) -> str:
    """校验 JSON 并返回详细错误信息"""
    text_stripped = text.strip()
    if not text_stripped:
        return "Error: empty input"

    try:
        json.loads(text_stripped)
    except json.JSONDecodeError as e:
        line = e.lineno
        col = e.colno
        pos = e.pos
        msg = e.msg

        lines = text_stripped.splitlines()
        context_line = lines[line - 1] if line <= len(lines) else ""

        error_info = [
            f"Invalid JSON at line {line}, column {col} (position {pos})",
            f"Error: {msg}",
            f"Line content: {context_line!r}",
            _get_error_context(text_stripped, pos),
        ]
        return "\n".join(error_info)

    # 通过校验，返回结构概览
    parsed = json.loads(text_stripped)
    summary = _type_summary(parsed, depth=0)
    return f"Valid JSON\nType: {type(parsed).__name__}\nSummary: {summary}"


def _type_summary(data: Any, depth: int = 0, max_depth: int = 2) -> str:
    """生成 JSON 结构概览"""
    if depth > max_depth:
        return "..."
    if isinstance(data, dict):
        if not data:
            return "{}"
        items = []
        for k, v in list(data.items())[:5]:
            items.append(f"{k!r}: {_type_summary(v, depth + 1)}")
        suffix = f", +{len(data) - 5} more" if len(data) > 5 else ""
        return "{" + ", ".join(items) + suffix + "}"
    if isinstance(data, list):
        if not data:
            return "[]"
        inner = _type_summary(data[0], depth + 1)
        suffix = f", +{len(data) - 1} more" if len(data) > 1 else ""
        return f"[{inner}{suffix}]"
    if isinstance(data, str):
        return f"str({len(data)})"
    if isinstance(data, bool):
        return "bool"
    if isinstance(data, (int, float)):
        return "number"
    if data is None:
        return "null"
    return type(data).__name__


def _json_format(text: str, indent: int = 2, compact: bool = False) -> str:
    """格式化 JSON"""
    parsed = json.loads(text.strip())
    if compact:
        return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
    return json.dumps(parsed, ensure_ascii=False, indent=indent)


def _json_query(text: str, path: str) -> str:
    """按路径查询 JSON 值"""
    parsed = json.loads(text.strip())
    result = _resolve_path(parsed, path)
    return json.dumps(result, ensure_ascii=False, indent=2)


def _json_repair(text: str) -> str:
    """自动修复常见 JSON 问题"""
    original = text.strip()
    if not original:
        return "Error: empty input"

    repairs: list[str] = []
    current = original

    # Pass 1: 单引号 → 双引号
    if "'" in current:
        # 仅替换 key 和 string value 周围的单引号
        fixed = re.sub(r"(?<!\\)'", '"', current)
        if fixed != current:
            repairs.append("replaced single quotes with double quotes")
            current = fixed

    # Pass 2: 移除多余尾逗号
    for pattern, desc in [
        (r",\s*}", "removed trailing comma before }"),
        (r",\s*]", "removed trailing comma before ]"),
    ]:
        new = re.sub(pattern, lambda m: m.group()[1:], current)
        if new != current:
            repairs.append(desc)
            current = new

    # Pass 3: Python 常量 → JSON 常量
    for old, new in [("True", "true"), ("False", "false"), ("None", "null")]:
        if old in current:
            current = current.replace(old, new)
            repairs.append(f"replaced {old} with {new}")

    # Pass 4: 尝试给未加引号的 key 加引号
    # 匹配 {key: 或 ,key: 模式
    fixed = re.sub(
        r"([{,])\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*:",
        r'\1"\2":',
        current,
    )
    if fixed != current:
        repairs.append("added quotes around unquoted keys")
        current = fixed

    # 尝试解析修复结果
    try:
        parsed = json.loads(current)
        result = json.dumps(parsed, ensure_ascii=False, indent=2)
        repair_log = "; ".join(repairs) if repairs else "no repairs needed"
        return f"Repaired OK ({repair_log})\n{result}"
    except json.JSONDecodeError as e:
        return (
            f"Repair failed: {e.msg} at line {e.lineno}\n"
            f"After repairs ({'; '.join(repairs) if repairs else 'none'}):\n{current}"
        )


def _run(args: dict) -> str:
    action = args.get("action", "validate")
    json_data = args.get("json_data", "")

    if action == "validate":
        return _json_validate(json_data)
    elif action == "format":
        try:
            indent = args.get("indent", 2)
            compact = args.get("compact", False)
            return _json_format(json_data, indent=indent, compact=compact)
        except json.JSONDecodeError as e:
            return f"Format failed: {e.msg} at line {e.lineno}"
    elif action == "query":
        path = args.get("path", "")
        try:
            return _json_query(json_data, path)
        except json.JSONDecodeError as e:
            return f"Query failed (invalid JSON): {e.msg} at line {e.lineno}"
        except Exception as e:
            return f"Query failed: {e}"
    elif action == "repair":
        return _json_repair(json_data)
    else:
        return f"Unknown action: {action} (use: validate, format, query, repair)"


tool = ToolDef(
    name="json_tool",
    description=(
        "JSON processing tool: validate (check + show structure), "
        "format (pretty-print or compact), "
        "query (dot-path like key.sub[0].field), "
        "repair (fix trailing commas, single quotes, unquoted keys, Python constants)."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["validate", "format", "query", "repair"],
                "description": "Operation to perform",
            },
            "json_data": {
                "type": "string",
                "description": "JSON string to process",
            },
            "path": {
                "type": "string",
                "description": "Dot-path for query action, e.g. 'data.items[0].name'",
            },
            "indent": {
                "type": "integer",
                "description": "Indent spaces for format action (default 2)",
            },
            "compact": {
                "type": "boolean",
                "description": "Compress output for format action (default false)",
            },
        },
        "required": ["action", "json_data"],
    },
    run=_run,
    capability=ToolCapability.READ_ONLY,
)
