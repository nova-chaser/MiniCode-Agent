"""Hierarchical memory store backed by SQLite + FTS5 + optional BGE vectors.

Three scopes: user (per-project history), project (version-controlled), local (private).
Replaces the old JSONL-based persistence with real-time BM25 indexing and hybrid search.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

from ..config import is_enabled
from ..core_types import MemoryEntry
from .database import MemoryDatabase
from .searcher import HybridSearcher

if TYPE_CHECKING:
    from .vector_store import VectorStore


class MemoryStore:
    """Three-tier memory persistence with hybrid search (BM25 + optional vectors)."""

    def __init__(self, workspace: str = ".", user_id: str = ""):
        self._workspace = Path(workspace).resolve()
        self._user_id = user_id or "unknown"

        self._db = MemoryDatabase(workspace, user_id)
        self._vector: VectorStore | None = None
        self._searcher = HybridSearcher(self._db, None)

    # ── Initialization (call once after construction) ────────────

    def initialize(self) -> None:
        """Set up vector store and hybrid searcher. Must be called after construction."""
        if is_enabled("MINICODE_VECTOR_ENABLED", True):
            try:
                from .vector_store import VectorStore

                model_path = str(
                    Path(__file__).resolve().parent.parent / "bge-small-zh-v1.5"
                )
                self._vector = VectorStore(model_path, self._db)
                self._searcher = HybridSearcher(self._db, self._vector)
                if self._vector.enabled:
                    entries = self._db.get_all()
                    self._vector.embed_all(entries)
            except Exception:
                import logging
                logging.getLogger(__name__).warning(
                    "Vector store init failed, falling back to BM25-only"
                )

    # ── CRUD ─────────────────────────────────────────────────────

    def add(
        self,
        scope: str,
        content: str,
        tags: list[str] | None = None,
        source: str = "",
    ) -> MemoryEntry:
        """Append a memory entry. Persists to SQLite and optionally embeds via BGE."""
        entry = MemoryEntry(
            id=uuid.uuid4().hex[:12],
            content=content,
            scope=scope,
            tags=tags or [],
            source=source,
            timestamp=time.time(),
            author=self._user_id,
        )
        self._db.add(entry)

        if self._vector and self._vector.enabled:
            self._vector.embed_entry(entry.id, content)

        return entry

    def load_all(self, scope: str | None = None) -> list[MemoryEntry]:
        """Load all entries, optionally filtered by scope. Sorted by timestamp DESC."""
        return self._db.get_all(scope)

    def count(self, scope: str | None = None) -> int:
        return self._db.count(scope)

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[MemoryEntry]:
        """Hybrid search (BM25 + vectors) across all memory entries."""
        return self._searcher.search(query, top_k, min_score)

    # ── Preferences ─────────────────────────────────────────────

    def set_preference(
        self, key: str, value: str | int | float | bool, category: str = "general"
    ) -> None:
        self._db.set_pref(key, json.dumps(value, ensure_ascii=False), category)

    def get_preference(self, key: str, category: str = "general", default=None):
        return self._db.get_pref(key, category, default)

    def list_preferences(self, category: str | None = None) -> dict:
        return self._db.list_prefs(category)

    def remove_preference(self, key: str, category: str = "general") -> bool:
        return self._db.remove_pref(key, category)

    # ── Code symbols (opt-in) ────────────────────────────────────

    def index_code_file(self, file_path: str) -> int:
        """Index symbols from a Python file into code_symbols table."""
        if not is_enabled("MINICODE_CODE_MEMORY_ENABLED", False):
            return 0
        from .code_indexer import CodeIndexer
        indexer = CodeIndexer(self._db)
        return indexer.index_file(file_path)

    def search_code_symbols(self, query: str, limit: int = 10) -> list[dict]:
        """Search indexed code symbols by name or docstring."""
        return self._db.search_symbols(query, limit)

    # ── Vector store access ──────────────────────────────────────

    @property
    def vector_store(self) -> VectorStore | None:
        return self._vector

    @property
    def has_vectors(self) -> bool:
        return self._vector is not None and self._vector.enabled
