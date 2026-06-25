"""
会话持久化 — 跨重启保存/恢复对话状态。

设计思路：
  MiniCode 的对话可能很长，重启后从头开始问很浪费。
  session.py 提供完整的会话生命周期管理：创建、保存、加载、列出、删除。

存储：
  使用 SQLite（通过 memory.MemoryDatabase），会话数据存在
  {workspace}/.minicode/minicode.db 的 sessions 表中。
  不再使用 ~/.minicode-lite/sessions/*.json 的旧方案。

Slash 命令支持：
  /sessions → list_sessions() + format
  /resume   → load_latest_session() 或 load_session(id)
  /new      → create_session()
  /save     → save_session()
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# ── 数据结构 ─────────────────────────────────────────────────────────────

@dataclass
class SessionData:
    """完整的会话状态，可持久化并跨重启恢复。

    包含：
      - 会话标识（id、创建/更新时间）
      - 工作区路径（恢复到哪个项目目录）
      - 模型名（恢复到哪个 LLM）
      - messages 列表（完整对话历史）
      - summary（首条消息简写，用于列表显示）
    """
    session_id: str
    created_at: float      # Unix 时间戳（秒）
    updated_at: float
    workspace: str          # 项目根目录
    model: str = ""         # LLM 模型名
    messages: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""       # 摘要文本

    @property
    def first_message(self) -> str:
        """取第一条用户消息的前 80 字符作为列表摘要。

        兼容两种 content 格式：
          - 字符串：直接截取前 80 字符
          - 列表（多模态/内容块）：提取第一个 text 块的内容
        """
        for msg in self.messages:
            if msg.get("role") == "user":
                content = msg.get("content", "")
                text = _extract_text(content)
                return text[:80]
        return ""


def _extract_text(content: Any) -> str:
    """从各种 content 格式中提取纯文本。

    支持：str、list[dict]（如 [{"type":"text","text":"hello"}]）、None。
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(str(block.get("text", "")))
            else:
                parts.append(str(block))
        return "".join(parts)
    return str(content)


@dataclass
class _IndexEntry:
    """会话索引中的轻量条目 — 只存元数据，不存 messages。

    列表页/cleanup 等只操作索引，避免加载完整 messages。
    """
    session_id: str
    created_at: float
    updated_at: float
    first_message: str
    message_count: int
    workspace: str
    model: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "first_message": self.first_message,
            "message_count": self.message_count,
            "workspace": self.workspace,
            "model": self.model,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> _IndexEntry:
        return cls(
            session_id=d["session_id"],
            created_at=d["created_at"],
            updated_at=d["updated_at"],
            first_message=d.get("first_message", ""),
            message_count=d.get("message_count", 0),
            workspace=d.get("workspace", ""),
            model=d.get("model", ""),
        )


# ── 数据库访问 ─────────────────────────────────────────────────────────

def _get_db(workspace: str = "") -> Any:
    """获取 MemoryDatabase 实例（惰性导入避免循环依赖）。"""
    from .memory.database import MemoryDatabase
    from .config import _detect_user_id

    ws = workspace or str(Path.cwd())
    return MemoryDatabase(ws, _detect_user_id())


# ── 公开 API ─────────────────────────────────────────────────────────────

def create_session(workspace: str = "", model: str = "") -> SessionData:
    """创建新会话（仅内存，未保存到磁盘）"""
    now = time.time()
    return SessionData(
        session_id=uuid.uuid4().hex[:12],
        created_at=now,
        updated_at=now,
        workspace=workspace or str(Path.cwd()),
        model=model,
    )


def save_session(session: SessionData) -> None:
    """保存会话到 SQLite sessions 表。"""
    session.updated_at = time.time()
    db = _get_db(session.workspace)
    db.save_session(
        session_id=session.session_id,
        created_at=session.created_at,
        updated_at=session.updated_at,
        workspace=session.workspace,
        model=session.model,
        summary=session.summary or session.first_message,
        messages=session.messages,
    )


def load_session(session_id: str, workspace: str = "") -> SessionData | None:
    """从数据库加载指定会话。不存在时返回 None。"""
    db = _get_db(workspace)
    data = db.load_session(session_id)
    if data is None:
        return None
    return SessionData(
        session_id=data["session_id"],
        created_at=data["created_at"],
        updated_at=data["updated_at"],
        workspace=data["workspace"],
        model=data["model"],
        messages=data["messages"],
        summary=data["summary"],
    )


def load_latest_session(workspace: str = "") -> SessionData | None:
    """加载最近更新的会话。按 workspace 过滤（传空则取全局最新）。"""
    db = _get_db(workspace)
    ws = workspace or ""
    data = db.load_latest_session(ws)
    if data is None:
        return None
    return SessionData(
        session_id=data["session_id"],
        created_at=data["created_at"],
        updated_at=data["updated_at"],
        workspace=data["workspace"],
        model=data["model"],
        messages=data["messages"],
        summary=data["summary"],
    )


def list_sessions(workspace: str = "") -> list[_IndexEntry]:
    """列出所有会话，按更新时间倒序。"""
    db = _get_db(workspace)
    rows = db.list_sessions()
    return [
        _IndexEntry(
            session_id=r["session_id"],
            created_at=r["created_at"],
            updated_at=r["updated_at"],
            first_message=r.get("summary", ""),
            message_count=r.get("message_count", 0),
            workspace=r.get("workspace", ""),
            model=r.get("model", ""),
        )
        for r in rows
    ]


def delete_session(session_id: str, workspace: str = "") -> bool:
    """删除指定会话。"""
    db = _get_db(workspace)
    return db.delete_session(session_id)


def cleanup_old_sessions(max_sessions: int = 50, workspace: str = "") -> int:
    """删除最旧的会话，保留最近 max_sessions 个。返回删除数量。"""
    db = _get_db(workspace)
    return db.cleanup_old_sessions(max_sessions)


# ── 格式化辅助 ─────────────────────────────────────────────────────────

def _fmt_ts(ts: float, fmt: str = "%Y-%m-%d %H:%M") -> str:
    """Unix 时间戳 → 可读时间字符串（UTC）。"""
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime(fmt)


def format_session_list(entries: list) -> str:
    """格式化会话列表为 CLI 展示文本。"""
    if not entries:
        return "No saved sessions found."
    lines = ["Saved sessions:", ""]
    for i, e in enumerate(entries, 1):
        sid = getattr(e, "session_id", "")
        ts = getattr(e, "updated_at", 0.0)
        ws = getattr(e, "workspace", "")
        mc = getattr(e, "message_count", 0)
        fm = getattr(e, "first_message", "")
        lines.append(f"  {i}. [{sid[:8]}] {_fmt_ts(ts)} - {ws}")
        lines.append(f"     Messages: {mc} | First: {fm}")
        lines.append("")
    lines.append(f"Total: {len(entries)} session(s)")
    return "\n".join(lines)


def format_session_resume(session: SessionData) -> str:
    """格式化恢复确认信息。"""
    return (
        f"Resuming session {session.session_id[:8]}\n"
        f"  Created:  {_fmt_ts(session.created_at, '%Y-%m-%d %H:%M:%S')}\n"
        f"  Updated:  {_fmt_ts(session.updated_at, '%Y-%m-%d %H:%M:%S')}\n"
        f"  Messages: {len(session.messages)}\n"
        f"  Workspace: {session.workspace}"
    )
