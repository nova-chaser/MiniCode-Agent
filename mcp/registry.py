from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from ..tools import ToolCapability, ToolDef, ToolRegistry
from .server import McpServerProcess

logger = logging.getLogger(__name__)


class McpToolManager:
    """MCP 工具管理器 — 动态发现 MCP 工具并注册到 ToolRegistry"""

    def __init__(self, registry: ToolRegistry):
        self.registry = registry
        self._servers: dict[str, McpServerProcess] = {}
        self._mcp_tools: dict[str, str] = {}  # tool_name -> server_name

    # ── 配置加载 ──

    @staticmethod
    def load_config() -> list[dict[str, Any]]:
        """从环境变量或配置文件加载 MCP server 配置"""
        servers: list[dict[str, Any]] = []

        # 1. 环境变量 MINICODE_MCP_SERVERS（JSON 字符串）
        env_servers = os.environ.get("MINICODE_MCP_SERVERS", "")
        if env_servers:
            try:
                parsed = json.loads(env_servers)
                if isinstance(parsed, list):
                    servers.extend(parsed)
            except json.JSONDecodeError:
                pass

        # 2. 配置文件 .minicode/mcp_servers.json
        config_path = Path.cwd() / ".minicode" / "mcp_servers.json"
        if config_path.exists():
            try:
                data = json.loads(config_path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    servers.extend(data)
            except (json.JSONDecodeError, OSError):
                pass

        return servers

    # ── 生命周期 ──

    def start_all(self, server_configs: list[dict[str, Any]]) -> int:
        """启动所有 MCP 服务器并注册其工具，失败的服务跳过并在日志中报告。返回注册的工具数量。"""
        count = 0

        for cfg in server_configs:
            name = cfg.get("name", "unnamed")
            command = cfg.get("command", [])
            env = cfg.get("env")

            if not command:
                continue

            try:
                server = McpServerProcess(name, command, env=env)
                server.start()
                self._servers[name] = server

                result = server.send_request("tools/list")
                tools_list = result.get("tools", []) if result else []

                for t in tools_list:
                    self._register_mcp_tool(name, t)
                    count += 1

            except Exception as e:
                print(f"[MCP] Failed to start '{name}': {e}")
                logger.warning("MCP server '%s' failed, skipping: %s", name, e)
                # 清理此 server（如果已在 _servers 中注册）
                s = self._servers.pop(name, None)
                if s:
                    try:
                        s.stop()
                    except Exception:
                        pass
                continue

        return count

    def stop_all(self) -> None:
        """停止所有 MCP 服务器"""
        for name, server in list(self._servers.items()):
            try:
                server.stop()
            except Exception as e:
                logger.warning("MCP server '%s' stop error: %s", name, e)
        self._servers.clear()
        self._mcp_tools.clear()

    def remove_server(self, name: str) -> None:
        """移除单个 MCP 服务器"""
        server = self._servers.pop(name, None)
        if server:
            try:
                server.stop()
            except Exception:
                pass
        # 注销此服务器注册的工具
        to_remove = [tn for tn, sn in self._mcp_tools.items() if sn == name]
        for tn in to_remove:
            self._mcp_tools.pop(tn, None)

    # ── 内部：注册 MCP 工具到 ToolRegistry ──

    def _register_mcp_tool(self, server_name: str, tool_desc: dict[str, Any]) -> None:
        tool_name = f"{server_name}_{tool_desc.get('name', 'unknown')}"
        input_schema = tool_desc.get("inputSchema", tool_desc.get("parameters", {}))
        server_ref = self._servers[server_name]

        def make_run(srv: McpServerProcess, t_name: str):
            def run(args: dict[str, Any]) -> str:
                result = srv.send_request("tools/call", {
                    "name": t_name,
                    "arguments": args,
                })
                if result is None:
                    return "Error: no result from MCP server"
                # MCP tool result 通常是 content 列表
                content = result.get("content", [])
                parts = []
                for block in content:
                    if isinstance(block, dict):
                        parts.append(str(block.get("text", block.get("data", ""))))
                    else:
                        parts.append(str(block))
                return "\n".join(parts)

            return run

        tool = ToolDef(
            name=tool_name.replace(" ", "_"),
            description=tool_desc.get("description", ""),
            input_schema=input_schema,
            run=make_run(server_ref, tool_desc["name"]),
            capability=ToolCapability.READ_ONLY,  # MCP 默认可并发
        )

        self.registry.register(tool)
        self._mcp_tools[tool_name] = server_name


def is_mcp_enabled() -> bool:
    return os.environ.get("MINICODE_ENABLE_MCP", "0") not in ("0", "false")
