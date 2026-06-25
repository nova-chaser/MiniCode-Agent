"""
混合检索引擎 — BM25 关键词 + BGE 向量 + RRF 融合。

这是记忆系统的"搜索引擎"核心。它同时跑两种搜索，然后用
Reciprocal Rank Fusion (RRF) 算法把两份结果合并成一份排序列表。

为什么需要混合检索？
  - BM25（关键词）擅长精确匹配 — "JWT token" 能准确找到相关文档
  - 向量（语义）擅长模糊匹配 — "如何连接数据库" 能语义联想到 "Postgres 配置"
  - 单独用任一种都有盲区，融合后互补

RRF 算法原理：
  给每个文档按它在各排行榜中的排名打分：
    score = 1/(k + rank)
  其中 k=60 是标准常数（降低排名波动的影响）。
  排名 1 → 1/61 ≈ 0.016，排名 100 → 1/160 ≈ 0.006
  同一文档在两个排行榜都出现，分数就叠加 → 两个引擎都认为相关时排名更高。

候选池扩大策略：
  取 top_k × 4 的候选，给 RRF 更宽的候选范围去融合。
  比如你要 5 条结果，实际从 BM25 和向量各取 20 条候选，
  RRF 融合后再截断到 5 条。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from .database import MemoryDatabase
    from .vector_store import VectorStore
    from ..core_types import MemoryEntry


def rrf_fuse(
    ranked_lists: list[list[tuple[str, float]]],
    k: int = 60,
) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion：合并多个排序列表为一个。

    每个输入列表格式：[(item_id, original_score), ...]（按 score 降序）
    返回：[(item_id, fused_score), ...]（按 fused_score 降序）

    k=60 是学术界的标准取值，实践中对排名质量不敏感（k 从 30-100 结果差不多）。
    """
    scores: dict[str, float] = {}
    for results in ranked_lists:
        # rank 从 1 开始，不是从 0。rank=1 是第一名
        for rank, (item_id, _) in enumerate(results, 1):
            scores[item_id] = scores.get(item_id, 0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


class HybridSearcher:
    """混合检索：BM25 + 向量 → RRF 融合 → MemoryEntry 结果。

    Usage:
        searcher = HybridSearcher(db, vector_store)
        results = searcher.search("JWT 认证", top_k=5)
        for entry in results:
            print(f"{entry.relevance:.4f} | {entry.content[:60]}")
    """

    def __init__(self, db: "MemoryDatabase", vector_store: "VectorStore | None" = None):
        self._db = db
        self._vector = vector_store
        # vector_store 为 None → BM25-only 模式（优雅降级）

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list["MemoryEntry"]:
        """搜索记忆，返回按相关性排序的 MemoryEntry 列表。

        流程：
          1. 从 BM25 取候选（top_k × 4 条）
          2. 从向量取候选（同样数量）
          3. RRF 融合两组排名
          4. 从 DB 加载完整的 MemoryEntry 对象
          5. 设置 relevance 字段、过滤 min_score、截断到 top_k
        """
        # 候选池大小：取 top_k × 4，至少 20 条
        candidate_count = max(top_k * 4, 20)
        ranked_lists: list[list[tuple[str, float]]] = []

        # ── 路 1：BM25 关键词检索（FTS5） ──
        try:
            bm25_entries = self._db.search_fts(query, limit=candidate_count)
            # 转换 BM25 rank 为伪分数（排名越靠前分数越高）
            bm25_ranked = [(e.id, 1.0 / (i + 1)) for i, e in enumerate(bm25_entries)]
            ranked_lists.append(bm25_ranked)
        except Exception:
            # FTS5 遇到特殊字符可能抛 query syntax error → 跳过
            pass

        # ── 路 2：BGE 向量语义检索 ──
        if self._vector and self._vector.enabled:
            query_vec = self._vector.encode(query)
            if query_vec is not None:
                vec_results = self._vector.search(query_vec, top_k=candidate_count)
                ranked_lists.append(vec_results)

        # 两路都没结果
        if not ranked_lists:
            return []

        # ── RRF 融合 ──
        fused = rrf_fuse(ranked_lists)

        # ── 加载 MemoryEntry + 设置 relevance ──
        results: list["MemoryEntry"] = []
        for memory_id, score in fused[:top_k]:
            entry = self._db.get(memory_id)
            if entry is not None and score >= min_score:
                entry.relevance = round(score, 4)  # 保留 4 位小数够用了
                results.append(entry)

        return results
