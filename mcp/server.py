from __future__ import annotations

import os
import subprocess
import sys
from io import BufferedReader, BufferedWriter
from typing import Any

from .protocol import JsonRpcRequest, JsonRpcResponse, MCP_PROTOCOL_VERSION, write_message, read_message


class McpServerProcess:
    """MCP 服务器子进程管理 — JSON-RPC over stdio"""

    # 命令白名单
    SAFE_COMMANDS = {
        "node", "python", "python3", "uvx", "npx", "deno", "bun",
    }

    # 危险字符
    DANGEROUS_CHARS = {"|", ";", "&", "`", "$", ">", "<", "("}

    def __init__(self, name: str, command: list[str], env: dict[str, str] | None = None):
        self.name = name
        self.command = command
        self.env = {**os.environ, **(env or {})}
        self._process: subprocess.Popen | None = None
        self._reader: BufferedReader | None = None
        self._writer: BufferedWriter | None = None

        self._validate()

    def _validate(self) -> None:
        """安全校验"""
        if not self.command:
            raise ValueError(f"MCP server '{self.name}': empty command")

        cmd_base = os.path.basename(self.command[0]).lower()
        if cmd_base not in self.SAFE_COMMANDS:
            raise ValueError(
                f"MCP server '{self.name}': command '{cmd_base}' not in whitelist {self.SAFE_COMMANDS}"
            )

        for part in self.command:
            if any(c in part for c in self.DANGEROUS_CHARS):
                raise ValueError(
                    f"MCP server '{self.name}': dangerous characters in '{part}'"
                )

    def start(self) -> None:
        """启动子进程"""
        self._process = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=self.env,
            text=False,
        )
        self._writer = self._process.stdin  # type: ignore
        self._reader = self._process.stdout  # type: ignore

        # 发送 initialize 请求
        init_req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "minicode-lite", "version": "1.0"},
            },
        }
        write_message(self._writer, init_req)
        resp = read_message(self._reader)
        if resp and resp.get("error"):
            raise RuntimeError(f"MCP init failed for '{self.name}': {resp['error']}")

        # 发送 initialized 通知
        write_message(self._writer, {
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
            "params": {},
        })

    def send_request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        """发送 JSON-RPC 请求，返回 result"""
        req = {
            "jsonrpc": "2.0",
            "id": id(req),
            "method": method,
            "params": params or {},
        }
        write_message(self._writer, req)
        resp = read_message(self._reader)
        if resp is None:
            raise ConnectionError(f"MCP server '{self.name}' closed connection")
        if resp.get("error"):
            raise RuntimeError(f"MCP error from '{self.name}': {resp['error']}")
        return resp.get("result")

    def stop(self, timeout: float = 5) -> None:
        """停止子进程"""
        if self._process is None:
            return
        try:
            try:
                self._process.terminate()
                self._process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
        finally:
            self._process = None
            self._reader = None
            self._writer = None

    @property
    def is_running(self) -> bool:
        return self._process is not None and self._process.poll() is None
