"""
工具系统 — 插件化架构的核心

设计思路：
  Agent 能做什么 = 它有哪些工具可用。每个工具是一个普通的 Python 文件，
  放在 tools/ 目录下，导出一个 module-level 的 `tool` 变量即可。
  系统启动时自动扫描注册，无需修改任何注册代码。

工具的三种能力标签：
  - READ_ONLY: 读文件、搜索 — 任何时候都能并发执行
  - CONCURRENCY_SAFE: 执行命令 — 可并发但不是无害的
  - DESTRUCTIVE: 写文件 — 必须串行，且触发权限审查

这些标签决定了调度器的并发/串行拆分策略和权限审查的自动批准阈值。
"""

from __future__ import annotations

import importlib
import logging
import os
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable

from ..core_types import ToolCall, ToolResult

logger = logging.getLogger(__name__)


class ToolCapability(Enum):
    """工具能力标签 — 决定调度策略和权限审查规则"""
    READ_ONLY = "read_only"                 # 纯读取，无限并发
    CONCURRENCY_SAFE = "concurrency_safe"   # 可并发但有副作用（如执行命令）
    DESTRUCTIVE = "destructive"            # 修改操作，必须串行 + 需确认


@dataclass
class ToolDef:
    """工具定义。

    每个 .py 模块只需导出一个 module-level `tool: ToolDef`，
    auto_discover() 会自动发现并注册。例如::

        # read_file.py
        tool = ToolDef(
            name="read_file",
            description="Read the contents of a file",
            input_schema={...},
            run=_run,
            capability=ToolCapability.READ_ONLY,
        )
    """
    name: str
    description: str
    input_schema: dict[str, Any]    # OpenAI function calling JSON Schema
    run: Callable[..., Any]         # (args: dict) -> str | ToolResult
    capability: ToolCapability = ToolCapability.CONCURRENCY_SAFE


class ToolRegistry:
    """工具注册表 — 管理所有可用工具，支持目录自动发现。

    两种注册方式：
      1. 手动 register() — 用于 MCP 等非文件来源的工具
      2. auto_discover() — 启动时自动扫描 tools/ 目录
    """

    _SKIP_MODULES = {"__init__", "scheduler"}  # 非工具模块，扫描时跳过

    def __init__(self):
        self._tools: dict[str, ToolDef] = {}

    def register(self, tool: ToolDef) -> None:
        """手动注册一个工具（MCP 等外部来源使用）"""
        self._tools[tool.name] = tool

    def get(self, name: str) -> ToolDef | None:
        return self._tools.get(name)

    def list(self) -> list[dict[str, Any]]:
        """输出 OpenAI function calling 格式的工具列表，供 LLM API 消费"""
        result = []
        for t in self._tools.values():
            result.append({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                },
            })
        return result

    def execute(self, tc: ToolCall) -> ToolResult:
        """直接执行工具调用 — 供 Sub-Agent 使用（绕过调度器和权限审查）。

        主 Agent 的工具调用应该通过 ToolScheduler，而不是直接调这里。
        Sub-Agent 的所有工具都经过此处，因为它们内部自主执行、无需人工确认。
        """
        start = time.time()
        tool = self._tools.get(tc.name)

        if tool is None:
            return ToolResult(
                success=False,
                output=f"Unknown tool: {tc.name}",
                tool_name=tc.name,
                duration=time.time() - start,
            )

        try:
            output = tool.run(tc.arguments)
            # 工具可以直接返回 ToolResult（用于 ask_user 等需暂停的场景）
            if isinstance(output, ToolResult):
                output.tool_name = tc.name
                output.duration = time.time() - start
                return output
            return ToolResult(
                success=True,
                output=str(output),
                tool_name=tc.name,
                duration=time.time() - start,
            )
        except Exception as e:
            return ToolResult(
                success=False,
                output=f"Error executing {tc.name}: {e}",
                tool_name=tc.name,
                duration=time.time() - start,
            )

    # ── 插件化自动发现 ──────────────────────────────────
    # 这是实现"新增工具零改动"的关键：
    #   1. 在 tools/ 目录新建 .py 文件
    #   2. 定义一个 `tool = ToolDef(...)`
    #   3. 完成。系统启动时自动注册。
    # ─────────────────────────────────────────────────────

    def auto_discover(self) -> int:
        """扫描 tools/ 目录，自动导入并注册所有工具模块。

        约定：每个 .py 文件导出一个 module-level `tool: ToolDef` 变量。
        文件名 = 工具名（read_file.py → read_file），文件名无特殊要求。
        返回成功注册的工具数量。
        """
        tools_dir = os.path.dirname(os.path.abspath(__file__))
        count = 0

        for fname in sorted(os.listdir(tools_dir)):
            if not fname.endswith(".py"):
                continue
            mod_name = fname[:-3]
            if mod_name in self._SKIP_MODULES:
                continue

            try:
                # 动态导入：tools/foo.py → minicode_lite.tools.foo
                mod = importlib.import_module(
                    f".{mod_name}", __package__ or "minicode_lite.tools"
                )
                if hasattr(mod, "tool"):
                    self.register(mod.tool)
                    count += 1
                else:
                    logger.debug("Skip %s: no `tool` export", mod_name)
            except Exception as e:
                logger.warning("Skip tool %s: %s (%s)", mod_name, type(e).__name__, e)

        return count
