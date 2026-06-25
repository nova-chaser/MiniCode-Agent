"""
Human-in-the-loop (HITL) 权限系统 — 在危险操作前让人工确认。

设计思路：
  Agent 不应该无条件执行所有操作。写文件、运行命令、删东西 —
  这些操作在你不知情的情况下执行是非常危险的。
  权限系统在"工具调度器执行之前"插了一脚，把高危调用拦下来问你。

权限层级（从松到严）：
  1. 自动批准 — 纯读取、已知无害操作 → 直接放行，不打扰用户
  2. 分类判定 — 根据工具类型/命令内容判断危险程度
  3. 用户询问 — 中等以上风险 → 弹出 CLI 确认提示
  4. 持久记忆 — 用户可以选择"永远允许"或"永远拒绝"同类操作

为什么子 Agent 绕过权限？
  Sub-Agent 通过 ToolRegistry.execute() 直接执行，不经调度器。
  这是因为子 Agent 是自主完成封闭任务的，它的权限已经在角色层面约束了
  （Explorer 只能读、Implementer 可以写但范围限定）。
  如果子 Agent 每一步都要确认，它会从"并行工人"变成"每步都要问你的机器人"。

命令危险等级判定：
  安全：ls, cat, echo, mkdir（无 -rf 的 rm）...
  危险：rm -rf, sudo, chmod 777, git reset --hard, git push --force...
  极度危险：dd, mkfs, format — 直接操作磁盘/分区

持久化存储：
  {workspace}/.minicode/minicode.db → permissions 表（SQLite，ACID 保证）
"""

from __future__ import annotations

import json
import os
import sys
from enum import Enum
from pathlib import Path
from typing import Any

from .core_types import ToolCall, ToolResult


# ── 四种决策类型 ──────────────────────────────────────────────────────────

class PermissionDecision(str, Enum):
    """用户对权限询问的四种回答"""
    ALLOW_ONCE = "allow_once"        # 本次允许，下次同样操作还问
    ALLOW_ALWAYS = "allow_always"    # 本次 + 以后都自动允许（持久化到数据库）
    DENY_ONCE = "deny_once"          # 本次拒绝，下次同样操作还问
    DENY_ALWAYS = "deny_always"      # 本次 + 以后都自动拒绝（持久化到数据库）


# ── 命令危险等级分类 ───────────────────────────────────────────────────────

def _classify_command(command: str) -> str | None:
    """分析命令字符串，返回危险原因字符串，安全命令返回 None。

    分类逻辑是白名单+黑名单的混合：
      - 白名单：为空、无匹配危险模式 → None（安全）
      - 黑名单：匹配已知危险模式 → 返回原因字符串

    危险等级：
      LEVEL 1（磁盘破坏）: dd, mkfs, fdisk, format → 直接阻止
      LEVEL 2（灾难删除）: rm -rf, del /s, rmdir /s → 直接阻止
      LEVEL 3（权限提升）: sudo, chmod 777 → 需要确认
      LEVEL 4（Git 破坏）: git reset --hard, git push --force → 需要确认
      LEVEL 5（外部影响）: npm publish, 解释器执行 → 需要确认
    """
    cmd = command.strip()
    if not cmd:
        return None
    cmd_lower = cmd.lower()

    # LEVEL 1: 磁盘分区操作 — 极度危险
    for prefix in ("dd ", "mkfs", "fdisk ", "format "):
        if cmd_lower.startswith(prefix):
            return f"'{cmd.split()[0]}' can modify or destroy disk partitions"

    # LEVEL 2: 递归强制删除 — 可能导致不可恢复的数据丢失
    if "rm " in cmd_lower:
        flags = "".join(a for a in cmd_lower.split() if a.startswith("-"))
        if "r" in flags and "f" in flags:
            return "rm -rf can cause catastrophic data loss"

    # Windows 版灾难删除命令
    for pattern, prog in (("del /s", "del /s"), ("del /q", "del /q"),
                          ("rmdir /s", "rmdir /s"), ("rd /s", "rd /s")):
        if pattern in cmd_lower:
            return f"'{prog}' can recursively delete files"

    # LEVEL 3: 权限提升 — 可能绕过系统安全机制
    if cmd_lower.startswith("sudo "):
        return "sudo escalates privileges"
    if "chmod 777" in cmd_lower or "chmod -R 777" in cmd_lower:
        return "chmod 777 opens permissions to all users"

    # LEVEL 4: Git 破坏性操作
    if cmd_lower.startswith("git "):
        if "reset" in cmd_lower and "--hard" in cmd_lower:
            return "git reset --hard can discard local changes"
        if "clean" in cmd_lower:
            return "git clean can delete untracked files"
        if "push" in cmd_lower and ("--force" in cmd_lower or " -f" in cmd_lower):
            return "git push --force rewrites remote history"
        if "checkout" in cmd_lower and "-- " in cmd_lower:
            return "git checkout -- can overwrite working tree files"

    # LEVEL 5: 外部副作用
    if "npm publish" in cmd_lower:
        return "npm publish affects a registry outside this machine"

    # 解释器：可以执行任意脚本，存在注入风险
    for interpreter in ("python", "python3", "pythonw", "node", "bun",
                        "bash", "sh", "zsh", "fish", "powershell", "pwsh"):
        if cmd_lower.startswith(f"{interpreter} "):
            return f"'{interpreter}' can execute arbitrary local code"

    return None  # 未匹配任何危险模式 → 视为安全


# ── 工具分类 ──────────────────────────────────────────────────────────────

from .tools import ToolCapability

# 永远自动批准的工具：只读 + 任务派发 + 用户交互
# 这些操作不会修改磁盘内容或执行外部命令
_AUTO_APPROVE_TOOLS = frozenset({
    "read_file", "web_fetch", "json_tool", "task", "todo_write", "ask_user"
})


def _classify_tool(tc: ToolCall, tool_cap: ToolCapability | None) -> tuple[str, str | None]:
    """根据工具类型和能力标签判定：auto_approve（自动批准）还是 prompt（询问用户）。

    返回 (decision_base, reason)
      decision_base: "auto_approve" | "prompt"
      reason: 危险原因描述（prompt 时有值）
    """
    # 白名单工具 → 直接放行
    if tc.name in _AUTO_APPROVE_TOOLS:
        return ("auto_approve", None)

    # READ_ONLY 能力的工具 → 自动批准（只读不写）
    if tool_cap == ToolCapability.READ_ONLY:
        return ("auto_approve", None)

    # DESTRUCTIVE 能力的工具 → 必须询问
    if tool_cap == ToolCapability.DESTRUCTIVE:
        if tc.name == "write_file":
            path = tc.arguments.get("path", "<unknown>")
            return ("prompt", f"write_file to {path}")
        return ("prompt", f"{tc.name} (destructive)")

    # CONCURRENCY_SAFE 中最常见的是 run_command — 需要分析命令内容
    if tc.name == "run_command":
        command = tc.arguments.get("command", "")
        reason = _classify_command(command)
        if reason:
            return ("prompt", reason)  # 危险命令
        return ("auto_approve", None)  # 安全命令

    # 其余 CONCURRENCY_SAFE 工具，保守起见询问
    return ("prompt", f"{tc.name} (may have side effects)")



# ── PermissionStore ──────────────────────────────────────────────────────────

class PermissionStore:
    """持久化存储用户的 "always allow" / "always deny" 决定。

    存储到 SQLite permissions 表（{workspace}/.minicode/minicode.db），
    每个项目独立的权限边界。

    存储结构（SQLite 表）：
      decision_type | tool_name   | signature
      always_allow  | write_file  | C:/absolute/path/to/file.py
      always_deny   | run_command | rm -rf /

    签名：
      不同工具有不同的签名方式：
        - write_file → 文件的绝对路径
        - run_command → 命令字符串
        - 其他 → 子类参数或工具名
    """

    def __init__(self, workspace: str = ".", user_id: str = ""):
        self._workspace = workspace
        self._user_id = user_id
        # 会话内缓存：避免同一轮对话重复查库
        self._data: dict[str, dict[str, list[str]]] = {}

    # ── 数据库访问 ──

    def _get_db(self):
        """惰性导入 MemoryDatabase，避免循环依赖。"""
        from .memory.database import MemoryDatabase
        return MemoryDatabase(self._workspace, self._user_id)

    def _ensure_loaded(self) -> None:
        """首次查询时加载全部权限到内存缓存。"""
        if self._data:
            return
        self._data = {"always_allow": {}, "always_deny": {}}

    # ── 查询 ──

    def is_allowed(self, tool_name: str, signature: str) -> bool:
        """检查该签名是否在 always_allow 列表中"""
        self._ensure_loaded()
        # 先查内存缓存
        allowed = self._data.get("always_allow", {})
        if signature in allowed.get(tool_name, []):
            return True
        # 缓存未命中 → 查数据库
        db = self._get_db()
        result = db.is_permission_allowed(tool_name, signature)
        if result:
            self._data.setdefault("always_allow", {}).setdefault(tool_name, []).append(signature)
        return result

    def is_denied(self, tool_name: str, signature: str) -> bool:
        """检查该签名是否在 always_deny 列表中"""
        self._ensure_loaded()
        denied = self._data.get("always_deny", {})
        if signature in denied.get(tool_name, []):
            return True
        db = self._get_db()
        result = db.is_permission_denied(tool_name, signature)
        if result:
            self._data.setdefault("always_deny", {}).setdefault(tool_name, []).append(signature)
        return result

    def add_allow(self, tool_name: str, signature: str) -> None:
        """添加到 always_allow 列表并持久化"""
        self._ensure_loaded()
        self._data.setdefault("always_allow", {}).setdefault(tool_name, [])
        if signature not in self._data["always_allow"][tool_name]:
            self._data["always_allow"][tool_name].append(signature)
        db = self._get_db()
        db.add_permission_allow(tool_name, signature)

    def add_deny(self, tool_name: str, signature: str) -> None:
        """添加到 always_deny 列表并持久化"""
        self._ensure_loaded()
        self._data.setdefault("always_deny", {}).setdefault(tool_name, [])
        if signature not in self._data["always_deny"][tool_name]:
            self._data["always_deny"][tool_name].append(signature)
        db = self._get_db()
        db.add_permission_deny(tool_name, signature)


# ── 签名生成 ──────────────────────────────────────────────────────────────

def _normalize_path(path_str: str) -> str:
    """将路径规范化为绝对路径。签名匹配依赖路径的一致性。"""
    try:
        return os.path.abspath(path_str)
    except Exception:
        return path_str


def _make_signature(tc: ToolCall) -> str:
    """为工具调用生成一个稳定的"签名"，用于持久化存储的匹配。

    不同工具类型的签名规则不同：
      - write_file  → 文件的绝对路径  → "C:/project/src/main.py"
      - run_command → 命令字符串       → "git status"
      - 其他        → 子类参数或工具名
    """
    if tc.name == "write_file":
        return _normalize_path(tc.arguments.get("path", ""))
    if tc.name == "run_command":
        return tc.arguments.get("command", "").strip()
    return tc.arguments.get("subagent_type", tc.name)


def _format_args_summary(tc: ToolCall) -> str:
    """格式化工具参数为可读的 CLI 展示字符串。

    write_file: 显示路径 + 内容前 80 字符预览
    run_command: 显示完整命令
    task: 显示子 Agent 类型 + 描述前 80 字符
    """
    if tc.name == "write_file":
        path = tc.arguments.get("path", "?")
        content = tc.arguments.get("content", "")
        preview = content[:80].replace("\n", "\\n")
        if len(content) > 80:
            preview += "..."
        return f"Path: {path}\n    Content: \"{preview}\""
    if tc.name == "run_command":
        return f"Command: {tc.arguments.get('command', '?')}"
    if tc.name == "task":
        stype = tc.arguments.get("subagent_type", "?")
        desc = tc.arguments.get("description", "?")[:80]
        return f"Sub-agent: {stype}\n    Description: {desc}"
    return str(tc.arguments)[:200]


# ── CLI 询问 ──────────────────────────────────────────────────────────────

def _prompt_user(tc: ToolCall, reason: str | None) -> PermissionDecision:
    """在终端打印权限询问提示，等待用户输入。

    提示格式：
      ! Tool: write_file
        Path: /project/secret.py
        Content: "API_KEY = 'sk-...'"
        Reason: write_file to /project/secret.py
        [y] allow once  [a] always allow  [n] deny once  [d] always deny
      >

    选择说明：
      y = 仅本次允许（下次同路径还问）
      a = 永久允许（持久化，下次自动跳过）
      n = 仅本次拒绝
      d = 永久拒绝（持久化，下次自动拒绝）
    """
    args_display = _format_args_summary(tc)
    reason_line = f"\n    Reason: {reason}" if reason else ""

    prompt_text = (
        f"\n  ! Tool: {tc.name}\n"
        f"    {args_display}{reason_line}\n"
        f"    [y] allow once  [a] always allow  [n] deny once  [d] always deny\n"
        f"  > "
    )

    while True:
        try:
            sys.stdout.write(prompt_text)
            sys.stdout.flush()
            choice = input().strip().lower()
        except (KeyboardInterrupt, EOFError):
            sys.stdout.write("\n")
            return PermissionDecision.DENY_ONCE  # Ctrl+C → 安全默认（拒绝）

        if choice in ("y", "yes"):
            return PermissionDecision.ALLOW_ONCE
        if choice in ("a", "always"):
            return PermissionDecision.ALLOW_ALWAYS
        if choice in ("n", "no"):
            return PermissionDecision.DENY_ONCE
        if choice in ("d", "deny"):
            return PermissionDecision.DENY_ALWAYS

        sys.stdout.write(f"  Invalid choice '{choice}'. Please choose [y/a/n/d].\n")


# ── 权限审查器 ────────────────────────────────────────────────────────────

class PermissionReviewer:
    """审查工具调用，决定执行还是拒绝。

    审查流程（优先级从高到低）：
      1. 检查持久化存储 — 用户之前说过的 "总是允许/拒绝"
      2. 自动分类      — READ_ONLY / 白名单工具直接放行
      3. 检查会话状态   — 用户刚说过的 "本次允许/拒绝"
      4. 询问用户      — 打出来让用户选 y/a/n/d
    """

    def __init__(self, workspace: str = ".", user_id: str = ""):
        self.workspace = _normalize_path(workspace)
        self.store = PermissionStore(self.workspace, user_id)
        self._session_allowed: set[tuple[str, str]] = set()
        self._session_denied: set[tuple[str, str]] = set()

    def review(self, tc: ToolCall, tool_cap: Any = None) -> ToolResult | None:
        """审查一个工具调用。返回 None 表示批准，返回 ToolResult 表示拒绝。

        被拒绝时返回的 ToolResult 会被调度器直接放入结果列表，
        该调用不会真正执行。
        """
        signature = _make_signature(tc)
        key = (tc.name, signature)

        # 步骤 0：检查持久化存储（优先于所有其他规则）
        if self.store.is_allowed(tc.name, signature):
            self._session_allowed.add(key)
            return None  # 用户说过"永远允许"
        if self.store.is_denied(tc.name, signature):
            return self._denial_result(tc, "denied by user (persistent)")

        # 步骤 1：自动分类（READ_ONLY + 白名单 → 直接放行）
        base, reason = _classify_tool(tc, tool_cap)
        if base == "auto_approve":
            return None

        # 步骤 2：检查会话内状态（用户在这一轮对话中做过的决定）
        if key in self._session_allowed:
            return None
        if key in self._session_denied:
            return self._denial_result(tc, "denied by user (session)")

        # 步骤 3：询问用户
        decision = _prompt_user(tc, reason)

        if decision == PermissionDecision.ALLOW_ONCE:
            self._session_allowed.add(key)
            return None
        if decision == PermissionDecision.ALLOW_ALWAYS:
            self.store.add_allow(tc.name, signature)  # 持久化，下次自动通过
            self._session_allowed.add(key)
            return None
        if decision == PermissionDecision.DENY_ONCE:
            self._session_denied.add(key)
            return self._denial_result(tc, "denied by user")
        if decision == PermissionDecision.DENY_ALWAYS:
            self.store.add_deny(tc.name, signature)  # 持久化，下次自动拒绝
            self._session_denied.add(key)
            return self._denial_result(tc, "denied by user (persistent)")

        return self._denial_result(tc, "unknown decision")

    def _denial_result(self, tc: ToolCall, reason: str) -> ToolResult:
        """构造一个表示"被拒绝"的 ToolResult，不执行任何实际操作。"""
        return ToolResult(
            success=False,
            output=f"Permission denied: {tc.name}. {reason}.",
            tool_name=tc.name,
            duration=0.0,
        )
