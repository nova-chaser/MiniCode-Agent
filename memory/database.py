"""
SQLite + FTS5 持久化层 — MiniCode-Lite 的唯一存储引擎。

统一管理：记忆、会话、权限、嵌入向量、代码符号、偏好设置。
所有数据存在同一个 SQLite 文件中，天然 ACID，无需手动原子写入。

为什么从 JSON/JSONL 换到 SQLite？
  1. JSONL 搜索需要读全文件 → O(n) 扫描，久了很慢
  2. 每次写入后 lazy 重建 TF-IDF → 写入后搜索不一致（dirty flag）
  3. SQLite FTS5 通过触发器自动同步 → 写入立即可搜（ACID 保证）
  4. 同一个 db 文件支持多表：记忆、向量、代码符号、偏好设置、会话、权限
  5. 天然 project 隔离：每个项目独立的 db 文件，不会跨项目串数据

设计要点：
  - memories 是物理主表，memories_fts 是 FTS5 虚拟表挂在它上面
  - 三个触发器（AFTER INSERT/UPDATE/DELETE）自动同步 FTS5 索引
  - WAL 模式支持读写并发（多 Agent 同时读不出错）
  - 首次使用时自动从旧 JSONL/JSON 迁移数据（对用户透明）
  - 旧数据迁移后重命名为 .bak，不自动删除（用户可以手动清理）

FTS5 是什么？
  SQLite 内置的全文搜索引擎，提供 BM25 相关性排序。
  相当于 SQLite 版的 Elasticsearch，但零依赖、零配置。
  搜索 "JWT auth" → FTS5 会按 BM25 算法对包含这些词的行打分排序。

文件布局：
  {workspace}/.minicode/
    └── minicode.db          ← 唯一的数据库文件

  旧路径（迁移后自动重命名为 .bak）：
    {workspace}/.minicode-memory/memory.db  → .minicode/minicode.db
    ~/.minicode-lite/sessions/*.json        → sessions 表
    ~/.minicode-lite/permissions.json       → permissions 表
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import sqlite3
import time
import uuid
from pathlib import Path

from ..core_types import MemoryEntry

logger = logging.getLogger(__name__)


# ── 数据库 Schema ─────────────────────────────────────────────────────────

# SCHEMA_SQL 整个 schema 定义在一个字符串中，用 executescript 一次执行。
# CREATE TABLE IF NOT EXISTS 保证幂等 — 多次执行不会报错。

SCHEMA_SQL = """
-- 主记忆表：所有记忆的"原文"存在这里
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    -- scope: user(跨项目) / project(当前项目内) / local(当前工作区)
    scope TEXT NOT NULL CHECK(scope IN ('user','project','local')),
    tags TEXT NOT NULL DEFAULT '[]',     -- JSON 数组字符串，如 '["python","db"]'
    source TEXT NOT NULL DEFAULT '',     -- 来源标记，如 "user_input" / "tool_result"
    timestamp REAL NOT NULL,            -- Unix 时间戳
    author TEXT NOT NULL DEFAULT '',
    embedding_hash TEXT DEFAULT ''      -- 内容的 SHA256，用于判断向量是否需要重新编码
);

-- FTS5 虚拟表：全文搜索引擎
-- content='memories' 表示这是外部内容表（不自己存数据，数据来自 memories 表）
-- content_rowid='rowid' 指定用 memories 的 rowid 作为关联键
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    content, tags, source,
    content='memories', content_rowid='rowid'
);

-- 触发器 1：INSERT 时自动同步到 FTS5
CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, content, tags, source)
    VALUES (new.rowid, new.content, new.tags, new.source);
END;

-- 触发器 2：DELETE 时自动从 FTS5 删除
-- 'delete' 是 FTS5 特殊指令，告诉引擎删除指定 rowid 的索引条目
CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content, tags, source)
    VALUES ('delete', old.rowid, old.content, old.tags, old.source);
END;

-- 触发器 3：UPDATE 时自动重建 FTS5 索引（先删后插）
-- FTS5 不支持原地更新，所以用 delete + insert 模式
CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content, tags, source)
    VALUES ('delete', old.rowid, old.content, old.tags, old.source);
    INSERT INTO memories_fts(rowid, content, tags, source)
    VALUES (new.rowid, new.content, new.tags, new.source);
END;

-- 嵌入向量表：512 维 float32 的 BGE 向量，以 BLOB 形式存储
-- 独立于主表，可以单独 DROP 重建而不影响记忆数据
CREATE TABLE IF NOT EXISTS embeddings (
    memory_id TEXT PRIMARY KEY REFERENCES memories(id) ON DELETE CASCADE,
    embedding BLOB NOT NULL,            -- numpy float32 array (512,) 的 .tobytes()
    model_version TEXT NOT NULL DEFAULT 'bge-small-zh-v1.5'
);

-- 代码符号表：AST 提取的函数/类/方法
CREATE TABLE IF NOT EXISTS code_symbols (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id TEXT REFERENCES memories(id) ON DELETE CASCADE,
    symbol_name TEXT NOT NULL,
    -- symbol_type: function(顶层函数) / method(类中的函数) / class / module
    symbol_type TEXT NOT NULL CHECK(symbol_type IN ('function','class','method','module')),
    signature TEXT,          -- 如 "login(username: str, password: str)"
    docstring TEXT,          -- 函数/类的文档字符串
    file_path TEXT NOT NULL,
    line_number INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_symbols_name ON code_symbols(symbol_name);

-- 偏好设置表：结构化的 key-value 存储
CREATE TABLE IF NOT EXISTS preferences (
    category TEXT NOT NULL,   -- 分组，如 "general" / "model" / "permissions"
    key TEXT NOT NULL,
    value TEXT NOT NULL,      -- JSON 字符串
    PRIMARY KEY (category, key)
);

-- 会话表：替代 ~/.minicode-lite/sessions/*.json
-- messages_json 存完整消息列表的 JSON 字符串（一次加载全部消息，无需子表）
CREATE TABLE IF NOT EXISTS sessions (
    session_id     TEXT PRIMARY KEY,
    created_at     REAL NOT NULL,                -- Unix 时间戳（秒）
    updated_at     REAL NOT NULL,
    workspace      TEXT NOT NULL DEFAULT '',      -- 项目绝对路径
    model          TEXT NOT NULL DEFAULT '',
    summary        TEXT NOT NULL DEFAULT '',      -- 首条消息摘要
    messages_json  TEXT NOT NULL DEFAULT '[]'     -- 完整消息列表 JSON
);

CREATE INDEX IF NOT EXISTS idx_sessions_updated
    ON sessions(updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_sessions_workspace
    ON sessions(workspace);

-- 权限表：替代 ~/.minicode-lite/permissions.json
-- UNIQUE 约束保证同一 tool+signature 对只存在一条记录
CREATE TABLE IF NOT EXISTS permissions (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    decision_type  TEXT NOT NULL
        CHECK(decision_type IN ('always_allow', 'always_deny')),
    tool_name      TEXT NOT NULL,
    signature      TEXT NOT NULL,                 -- 如绝对路径或命令字符串
    created_at     REAL NOT NULL DEFAULT (unixepoch()),
    UNIQUE(decision_type, tool_name, signature)
);

CREATE INDEX IF NOT EXISTS idx_permissions_lookup
    ON permissions(decision_type, tool_name, signature);
"""


class MemoryDatabase:
    """SQLite 支持的统一持久化 — 记忆 + 会话 + 权限。

    文件布局：
      {workspace}/.minicode/
        └── minicode.db       ← 唯一数据库文件

      ~/.minicode-lite/users/{user_id}/
        └── history/{project_hash}/     ← user scope 记忆（JSONL 迁移源）

      {workspace}/
        ├── .minicode-memory/           ← 旧路径，迁移后变 .bak
        └── .minicode-memory-local/     ← local scope 旧路径
    """

    def __init__(self, workspace: str = ".", user_id: str = ""):
        self._workspace = Path(workspace).resolve()
        self._user_id = user_id or "unknown"
        self._project_hash = hashlib.md5(
            str(self._workspace).encode()
        ).hexdigest()[:12]

        # 三套目录：user（全局）、project（项目）、local（工作区）
        self._user_root = Path.home() / ".minicode-lite" / "users" / self._user_id
        self._history_dir = self._user_root / "history" / self._project_hash
        self._project_dir = self._workspace / ".minicode-memory"
        self._local_dir = self._workspace / ".minicode-memory-local"

        # 新统一目录 + 数据库文件
        self._unified_dir = self._workspace / ".minicode"
        self._db_path = self._unified_dir / "minicode.db"

        # 迁移旧 db 文件（如果存在）
        self._migrate_db_location()
        self._unified_dir.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=5000")  # 5s 超时防并发写冲突

        self._conn.executescript(SCHEMA_SQL)
        self._conn.commit()

        # 自动迁移旧数据（三种来源，各自独立幂等）
        self._migrate_from_jsonl()
        self._migrate_sessions_from_json()
        self._migrate_permissions_from_json()

    def _migrate_db_location(self) -> None:
        """将旧的 {workspace}/.minicode-memory/memory.db 复制到新位置。

        新位置已存在则跳过；复制成功后旧文件重命名为 .db.bak。
        """
        old_db = self._project_dir / "memory.db"
        if not old_db.exists():
            return
        if self._db_path.exists():
            return  # 新位置已有，不动旧文件

        try:
            self._unified_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(old_db, self._db_path)
            old_db.rename(old_db.with_suffix(".db.bak"))
            logger.info("Migrated db: %s → %s", old_db, self._db_path)
        except OSError:
            logger.warning("Failed to migrate db from %s, starting fresh", old_db)

    # ── 目录辅助方法（向后兼容）─────────────────────────────────────────────

    def _scope_dir(self, scope: str) -> Path:
        """返回不同 scope 的文件目录（用于 JSONL 迁移时找旧文件）"""
        if scope == "user":
            return self._history_dir
        elif scope == "project":
            return self._project_dir
        elif scope == "local":
            return self._local_dir
        raise ValueError(f"Unknown scope: {scope}")

    # ── JSONL 自动迁移 ──────────────────────────────────────────────────────

    def _migrate_from_jsonl(self) -> None:
        """扫描三个 scope 目录下的 entries.jsonl，导入到 SQLite。

        迁移完成后将 jsonl 重命名为 .jsonl.bak（保留备份，不自动删除）。
        使用 INSERT OR IGNORE 避免重复导入（相同 id 跳过）。
        """
        for scope in ("user", "project", "local"):
            jsonl_path = self._scope_dir(scope) / "entries.jsonl"
            if not jsonl_path.exists():
                continue
            try:
                count = 0
                for line in jsonl_path.read_text(encoding="utf-8").strip().splitlines():
                    if not line:
                        continue
                    data = json.loads(line)
                    self._conn.execute(
                        "INSERT OR IGNORE INTO memories(id, content, scope, tags, source, timestamp, author) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            data.get("id", uuid.uuid4().hex[:12]),
                            data.get("content", ""),
                            data.get("scope", scope),
                            json.dumps(data.get("tags", [])),
                            data.get("source", ""),
                            data.get("timestamp", time.time()),
                            data.get("author", ""),
                        ),
                    )
                    count += 1
                self._conn.commit()
                jsonl_path.rename(jsonl_path.with_suffix(".jsonl.bak"))
                if count > 0:
                    logger.info("Migrated %d entries from %s", count, jsonl_path)
            except Exception:
                logger.warning("Failed to migrate %s, skipping", jsonl_path)

    # ── Session JSON 迁移 ───────────────────────────────────────────────────

    def _migrate_sessions_from_json(self) -> None:
        """将 ~/.minicode-lite/sessions/*.json 导入 sessions 表。

        扫描索引文件发现所有会话，逐个读 JSON 写入 SQLite。
        迁移完成后源文件重命名为 .json.bak，索引文件也重命名为 .bak。
        INSERT OR IGNORE 保证幂等（重复执行不报错）。
        """
        sessions_dir = Path.home() / ".minicode-lite" / "sessions"
        index_path = Path.home() / ".minicode-lite" / "sessions_index.json"

        if not sessions_dir.exists():
            return

        index_data: dict[str, dict] = {}
        if index_path.exists():
            try:
                raw = index_path.read_text(encoding="utf-8")
                if raw.strip():
                    data = json.loads(raw)
                    if isinstance(data, dict):
                        index_data = data
            except (json.JSONDecodeError, OSError):
                pass

        imported = 0
        for sid in list(index_data.keys()):
            s_file = sessions_dir / f"{sid}.json"
            if not s_file.exists():
                continue
            try:
                data = json.loads(s_file.read_text(encoding="utf-8"))
                self._conn.execute(
                    "INSERT OR IGNORE INTO sessions"
                    "(session_id, created_at, updated_at, workspace, model, summary, messages_json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        data.get("session_id", sid),
                        data.get("created_at", time.time()),
                        data.get("updated_at", time.time()),
                        data.get("workspace", ""),
                        data.get("model", ""),
                        data.get("summary", ""),
                        json.dumps(data.get("messages", []), ensure_ascii=False),
                    ),
                )
                imported += 1
                s_file.rename(s_file.with_suffix(".json.bak"))
            except (json.JSONDecodeError, OSError):
                logger.warning("Failed to migrate session %s, skipping", sid)

        if imported > 0:
            self._conn.commit()
            logger.info("Migrated %d session(s) from JSON", imported)
            if index_path.exists():
                try:
                    index_path.rename(index_path.with_suffix(".json.bak"))
                except OSError:
                    pass

    # ── Permissions JSON 迁移 ──────────────────────────────────────────────

    def _migrate_permissions_from_json(self) -> None:
        """将 ~/.minicode-lite/permissions.json 导入 permissions 表。

        结构：{"always_allow": {"tool_name": ["sig1", "sig2"]}, "always_deny": {...}}
        迁移完成后源文件重命名为 .json.bak。
        """
        perm_path = Path.home() / ".minicode-lite" / "permissions.json"
        if not perm_path.exists():
            return

        try:
            data = json.loads(perm_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return
            imported = 0
            for decision_type in ("always_allow", "always_deny"):
                tools = data.get(decision_type, {})
                if not isinstance(tools, dict):
                    continue
                for tool_name, signatures in tools.items():
                    if not isinstance(signatures, list):
                        continue
                    for sig in signatures:
                        self._conn.execute(
                            "INSERT OR IGNORE INTO permissions"
                            "(decision_type, tool_name, signature, created_at) "
                            "VALUES (?, ?, ?, ?)",
                            (decision_type, tool_name, str(sig), time.time()),
                        )
                        imported += 1
            if imported > 0:
                self._conn.commit()
                logger.info("Migrated %d permission(s) from JSON", imported)
                perm_path.rename(perm_path.with_suffix(".json.bak"))
        except (json.JSONDecodeError, OSError):
            logger.warning("Failed to migrate permissions, skipping")

    # ── CRUD ────────────────────────────────────────────────────────────────

    def add(self, entry: MemoryEntry) -> str:
        """插入一条记忆。返回 memory_id。FTS5 触发器自动同步索引。"""
        tags_json = json.dumps(entry.tags, ensure_ascii=False)
        self._conn.execute(
            "INSERT INTO memories(id, content, scope, tags, source, timestamp, author) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (entry.id, entry.content, entry.scope, tags_json, entry.source, entry.timestamp, entry.author),
        )
        self._conn.commit()
        return entry.id

    def get(self, memory_id: str) -> MemoryEntry | None:
        """按 ID 取单条记忆"""
        row = self._conn.execute(
            "SELECT id, content, scope, tags, source, timestamp, author "
            "FROM memories WHERE id = ?", (memory_id,)
        ).fetchone()
        if row is None:
            return None
        return self._row_to_entry(row)

    def get_all(self, scope: str | None = None) -> list[MemoryEntry]:
        """取所有记忆。可选按 scope 过滤。按时间倒序（最新的在前面）。"""
        if scope:
            rows = self._conn.execute(
                "SELECT id, content, scope, tags, source, timestamp, author "
                "FROM memories WHERE scope = ? ORDER BY timestamp DESC", (scope,)
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT id, content, scope, tags, source, timestamp, author "
                "FROM memories ORDER BY timestamp DESC"
            ).fetchall()
        return [self._row_to_entry(r) for r in rows]

    def count(self, scope: str | None = None) -> int:
        """记忆数量"""
        if scope:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM memories WHERE scope = ?", (scope,)
            ).fetchone()
        else:
            row = self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()
        return row[0] if row else 0

    def delete(self, memory_id: str) -> bool:
        """删除一条记忆。CASCADE 自动清理关联的嵌入向量和代码符号。"""
        cur = self._conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        self._conn.commit()
        return cur.rowcount > 0

    # ── FTS5 BM25 全文搜索 ─────────────────────────────────────────────────

    def search_fts(self, query: str, limit: int = 20) -> list[MemoryEntry]:
        """通过 FTS5 进行全文搜索，使用 BM25 相关性排序。

        为什么用 OR 而非 phrase matching？
          FTS5 的 MATCH '"JWT auth"' 是短语匹配，要求两个词相邻出现。
          记忆搜索需要的是"包含 JWT 也包含 auth"的文档，不要求相邻。
          所以拆成 "JWT" OR "auth" → 搜出更广的候选集。

        SQLite FTS5 的 MATCH 语法：
          token1 OR token2  → 包含任一 token 的行
          "token1 token2"   → 两个 token 必须相邻（短语匹配）
          token*             → 前缀匹配
        """
        # 拆分查询为独立 token 并 OR 连接
        tokens = []
        for t in query.split():
            # FTS5 特殊字符需要双引号转义（如 O'Connor → O''Connor）
            t = t.strip().replace('"', '""')
            if t:
                tokens.append(t)
        if not tokens:
            return []

        fts_query = " OR ".join(tokens)

        # JOIN memories_fts ON m.rowid = fts.rowid
        # FTS5 的 rank 列按 BM25 算法自动计算（零配置）
        rows = self._conn.execute(
            "SELECT m.id, m.content, m.scope, m.tags, m.source, m.timestamp, m.author "
            "FROM memories m "
            "JOIN memories_fts fts ON m.rowid = fts.rowid "
            "WHERE memories_fts MATCH ? "
            "ORDER BY rank "
            "LIMIT ?",
            (fts_query, limit),
        ).fetchall()
        return [self._row_to_entry(r) for r in rows]

    # ── 嵌入向量 ────────────────────────────────────────────────────────────

    def upsert_embedding(self, memory_id: str, embedding_blob: bytes, model_version: str = "bge-small-zh-v1.5") -> None:
        """插入或更新嵌入向量。BLOB 是 numpy float32 (512,) 的字节表示。"""
        self._conn.execute(
            "INSERT OR REPLACE INTO embeddings(memory_id, embedding, model_version) "
            "VALUES (?, ?, ?)",
            (memory_id, embedding_blob, model_version),
        )
        self._conn.commit()

    def get_embedding(self, memory_id: str) -> bytes | None:
        """取单条嵌入向量（二进制 BLOB）"""
        row = self._conn.execute(
            "SELECT embedding FROM embeddings WHERE memory_id = ?", (memory_id,)
        ).fetchone()
        return row[0] if row else None

    def get_all_embeddings(self) -> list[tuple[str, bytes]]:
        """取所有嵌入向量。VectorStore 启动时从此加载缓存。"""
        rows = self._conn.execute(
            "SELECT memory_id, embedding FROM embeddings"
        ).fetchall()
        return [(r[0], r[1]) for r in rows]

    def update_embedding_hash(self, memory_id: str, content_hash: str) -> None:
        """更新内容哈希。VectorStore 用此判断是否需要重新编码。"""
        self._conn.execute(
            "UPDATE memories SET embedding_hash = ? WHERE id = ?",
            (content_hash, memory_id),
        )
        self._conn.commit()

    def get_embedding_hash(self, memory_id: str) -> str | None:
        """获取内容哈希。与当前内容 SHA256 对比，相同则跳过重新编码。"""
        row = self._conn.execute(
            "SELECT embedding_hash FROM memories WHERE id = ?", (memory_id,)
        ).fetchone()
        return row[0] if row else None

    # ── 代码符号 ────────────────────────────────────────────────────────────

    def add_code_symbol(
        self,
        memory_id: str,
        symbol_name: str,
        symbol_type: str,
        signature: str,
        docstring: str,
        file_path: str,
        line_number: int,
    ) -> None:
        """添加一条代码符号记录（由 CodeIndexer 在写入 .py 文件后调用）。

        符号 = Python 中用 ast 解析出的 FunctionDef / ClassDef 节点。
        每个函数/类各一条记录。
        """
        self._conn.execute(
            "INSERT INTO code_symbols(memory_id, symbol_name, symbol_type, "
            "signature, docstring, file_path, line_number) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (memory_id, symbol_name, symbol_type, signature, docstring, file_path, line_number),
        )
        self._conn.commit()

    def search_symbols(self, query: str, limit: int = 10) -> list[dict]:
        """搜索代码符号。用 LIKE 进行子串匹配（符号名短，无需 FTS5）。"""
        rows = self._conn.execute(
            "SELECT symbol_name, symbol_type, signature, docstring, file_path, line_number "
            "FROM code_symbols "
            "WHERE symbol_name LIKE ? OR docstring LIKE ? "
            "LIMIT ?",
            (f"%{query}%", f"%{query}%", limit),
        ).fetchall()
        return [
            {
                "symbol_name": r[0], "symbol_type": r[1],
                "signature": r[2], "docstring": r[3],
                "file_path": r[4], "line_number": r[5],
            }
            for r in rows
        ]

    # ── 偏好设置 ────────────────────────────────────────────────────────────

    def set_pref(self, key: str, value: str, category: str = "general") -> None:
        """设置偏好值。value 会被 JSON 序列化存储。"""
        self._conn.execute(
            "INSERT OR REPLACE INTO preferences(category, key, value) VALUES (?, ?, ?)",
            (category, key, json.dumps(value, ensure_ascii=False)),
        )
        self._conn.commit()

    def get_pref(self, key: str, category: str = "general", default=None):
        """取偏好值。自动 JSON 反序列化，失败时返回原始字符串。"""
        row = self._conn.execute(
            "SELECT value FROM preferences WHERE category = ? AND key = ?",
            (category, key),
        ).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row[0])
        except (json.JSONDecodeError, TypeError):
            return row[0]

    def list_prefs(self, category: str | None = None) -> dict:
        """列出偏好。可按 category 过滤。返回嵌套 dict。"""
        if category:
            rows = self._conn.execute(
                "SELECT key, value FROM preferences WHERE category = ?", (category,)
            ).fetchall()
            return {r[0]: self._decode_pref_value(r[1]) for r in rows}
        rows = self._conn.execute(
            "SELECT category, key, value FROM preferences"
        ).fetchall()
        result: dict[str, dict] = {}
        for cat, key, val in rows:
            result.setdefault(cat, {})[key] = self._decode_pref_value(val)
        return result

    def remove_pref(self, key: str, category: str = "general") -> bool:
        """删除偏好设置。返回是否真的删除了东西。"""
        cur = self._conn.execute(
            "DELETE FROM preferences WHERE category = ? AND key = ?",
            (category, key),
        )
        self._conn.commit()
        return cur.rowcount > 0

    # ── 会话管理 ────────────────────────────────────────────────────────────

    def save_session(
        self,
        session_id: str,
        created_at: float,
        updated_at: float,
        workspace: str,
        model: str,
        summary: str,
        messages: list[dict],
    ) -> None:
        """保存/更新会话到 sessions 表（INSERT OR REPLACE 语义）。"""
        self._conn.execute(
            "INSERT OR REPLACE INTO sessions"
            "(session_id, created_at, updated_at, workspace, model, summary, messages_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                session_id,
                created_at,
                updated_at,
                workspace,
                model,
                summary,
                json.dumps(messages, ensure_ascii=False),
            ),
        )
        self._conn.commit()

    def load_session(self, session_id: str) -> dict | None:
        """按 ID 加载指定会话。返回 dict 或 None。"""
        row = self._conn.execute(
            "SELECT session_id, created_at, updated_at, workspace, model, summary, messages_json "
            "FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if row is None:
            return None
        return self._session_row_to_dict(row)

    def load_latest_session(self, workspace: str = "") -> dict | None:
        """加载最近更新的会话。可选按 workspace 过滤。"""
        if workspace:
            row = self._conn.execute(
                "SELECT session_id, created_at, updated_at, workspace, model, summary, messages_json "
                "FROM sessions WHERE workspace = ? "
                "ORDER BY updated_at DESC LIMIT 1",
                (workspace,),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT session_id, created_at, updated_at, workspace, model, summary, messages_json "
                "FROM sessions ORDER BY updated_at DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        return self._session_row_to_dict(row)

    def list_sessions(self) -> list[dict]:
        """列出所有会话，按更新时间倒序。返回轻量 dict 列表（不含 messages）。"""
        rows = self._conn.execute(
            "SELECT session_id, created_at, updated_at, workspace, model, summary, "
            "json_array_length(messages_json) AS msg_count "
            "FROM sessions ORDER BY updated_at DESC"
        ).fetchall()
        return [
            {
                "session_id": r[0],
                "created_at": r[1],
                "updated_at": r[2],
                "workspace": r[3],
                "model": r[4],
                "summary": r[5],
                "message_count": r[6],
            }
            for r in rows
        ]

    def delete_session(self, session_id: str) -> bool:
        """删除指定会话。返回是否真的删除了。"""
        cur = self._conn.execute(
            "DELETE FROM sessions WHERE session_id = ?", (session_id,)
        )
        self._conn.commit()
        return cur.rowcount > 0

    def cleanup_old_sessions(self, max_sessions: int = 50) -> int:
        """删除最旧的会话，保留最近 max_sessions 个。返回删除数量。"""
        rows = self._conn.execute(
            "SELECT session_id FROM sessions ORDER BY updated_at DESC"
        ).fetchall()
        if len(rows) <= max_sessions:
            return 0
        deleted = 0
        for (sid,) in rows[max_sessions:]:
            cur = self._conn.execute("DELETE FROM sessions WHERE session_id = ?", (sid,))
            deleted += cur.rowcount
        self._conn.commit()
        return deleted

    # ── 权限管理 ────────────────────────────────────────────────────────────

    def is_permission_allowed(self, tool_name: str, signature: str) -> bool:
        """检查 (tool_name, signature) 是否在 always_allow 表中。"""
        row = self._conn.execute(
            "SELECT 1 FROM permissions "
            "WHERE decision_type = 'always_allow' AND tool_name = ? AND signature = ?",
            (tool_name, signature),
        ).fetchone()
        return row is not None

    def is_permission_denied(self, tool_name: str, signature: str) -> bool:
        """检查 (tool_name, signature) 是否在 always_deny 表中。"""
        row = self._conn.execute(
            "SELECT 1 FROM permissions "
            "WHERE decision_type = 'always_deny' AND tool_name = ? AND signature = ?",
            (tool_name, signature),
        ).fetchone()
        return row is not None

    def add_permission_allow(self, tool_name: str, signature: str) -> None:
        """添加到 always_allow 列表（UNIQUE 约束自动防重复）。"""
        self._conn.execute(
            "INSERT OR IGNORE INTO permissions(decision_type, tool_name, signature, created_at) "
            "VALUES ('always_allow', ?, ?, ?)",
            (tool_name, signature, time.time()),
        )
        self._conn.commit()

    def add_permission_deny(self, tool_name: str, signature: str) -> None:
        """添加到 always_deny 列表（UNIQUE 约束自动防重复）。"""
        self._conn.execute(
            "INSERT OR IGNORE INTO permissions(decision_type, tool_name, signature, created_at) "
            "VALUES ('always_deny', ?, ?, ?)",
            (tool_name, signature, time.time()),
        )
        self._conn.commit()

    # ── 内部辅助 ────────────────────────────────────────────────────────────

    def _session_row_to_dict(self, row: tuple) -> dict:
        """把 sessions 表的行元组转为 dict。messages 从 JSON 字符串反序列化。"""
        messages = []
        try:
            messages = json.loads(row[6])
        except (json.JSONDecodeError, TypeError):
            pass
        return {
            "session_id": row[0],
            "created_at": row[1],
            "updated_at": row[2],
            "workspace": row[3],
            "model": row[4],
            "summary": row[5],
            "messages": messages,
        }

    def _row_to_entry(self, row: tuple) -> MemoryEntry:
        """把 SQL 行元组转为 MemoryEntry 对象。tags 从 JSON 字符串还原为列表。"""
        tags = []
        try:
            tags = json.loads(row[3])
        except (json.JSONDecodeError, TypeError):
            pass
        return MemoryEntry(
            id=row[0],
            content=row[1],
            scope=row[2],
            tags=tags,
            source=row[4],
            timestamp=row[5],
            author=row[6],
        )

    @staticmethod
    def _decode_pref_value(raw: str):
        """解码偏好值。JSON 反序列化，失败时原样返回。"""
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return raw

    # ── 清理 ────────────────────────────────────────────────────────────────

    def close(self) -> None:
        """关闭数据库连接。程序退出时调用。"""
        self._conn.close()
