from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


# ── JSON-RPC 消息类型 ──

@dataclass
class JsonRpcRequest:
    jsonrpc: str = "2.0"
    id: int | str | None = None
    method: str = ""
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class JsonRpcResponse:
    jsonrpc: str = "2.0"
    id: int | str | None = None
    result: Any = None
    error: dict[str, Any] | None = None


# ── MCP 常量 ──

MCP_PROTOCOL_VERSION = "2024-11-05"


# ── 消息帧读写（Content-Length header 格式）──

def write_message(writer: Any, msg: dict[str, Any]) -> None:
    """写入 Content-Length 帧"""
    data = json.dumps(msg, ensure_ascii=False).encode("utf-8")
    header = f"Content-Length: {len(data)}\r\n\r\n"
    writer.write(header.encode() + data)
    writer.flush()


def read_message(reader: Any) -> dict[str, Any] | None:
    """读取 Content-Length 帧"""
    line = reader.readline()
    if not line:
        return None
    line = line.strip()
    if not line.startswith(b"Content-Length:"):
        return None
    length = int(line.split(b":")[1].strip())
    # 读取空行
    reader.readline()
    # 读取 JSON body
    body = reader.read(length)
    if not body:
        return None
    return json.loads(body)
