"""
向量存储 — 用 ONNX Runtime 运行 BGE-small-zh-v1.5 做文本嵌入推理。

为什么用 ONNX 而非 PyTorch？
  - PyTorch 本体 2GB+，太大了
  - ONNX Runtime 只有 ~30MB
  - 推理速度在小模型（512 维）上没有明显差距
  - ONNX 是跨平台标准格式，模型导出一次到处跑

BGE-small-zh-v1.5：
  - BAAI 出品的中文嵌入模型
  - 512 维输出向量
  - 最大长度 512 token
  - CLS pooling + L2 归一化（不是 mean pooling！）

推理流程：
  文本 → BERT WordPiece Tokenizer
       → [CLS] + tokens[:510] + [SEP] + [PAD]×N（补齐 512）
       → ONNX 推理 → last_hidden_state (batch, 512, 512)
       → 取 CLS 位置 = hidden[:, 0, :] → (batch, 512)
       → L2 归一化 → 每个向量模长为 1

CLS pooling vs Mean pooling：
  BGE 模型用 CLS token 的输出作为整个句子的表示。
  这不同于 BERT 的标准做法（mean pooling）。
  BGE 在预训练时就针对 CLS pooling 做了对比学习优化。

向量搜索：
  因为所有向量都 L2 归一化了，余弦相似度 = 点积。
  query_vec @ matrix → 得分向量 → argsort 取 top_k。
  暴力计算在几千条级别是毫秒级，不需要 ANN 索引。

优雅降级：
  当 model.onnx / tokenizer.json 文件不存在，
  或 onnxruntime / tokenizers / numpy 包未安装时，
  VectorStore 自动进入 disabled 模式（enabled=False）。
  此时 encode() 返回 None，search() 被跳过，
  系统自动退化为 BM25-only 模式。
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING

# numpy 可能未安装 → 尝试导入，失败时置 None
# 这是"零依赖原则"的关键：硬依赖没有就不加载，不崩溃
try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore

if TYPE_CHECKING:
    from .database import MemoryDatabase
    from ..core_types import MemoryEntry

logger = logging.getLogger(__name__)

# ONNX 模型输入/输出名称（BERT 标准命名）
_INPUT_NAMES = ["input_ids", "attention_mask", "token_type_ids"]
_OUTPUT_NAME = "last_hidden_state"
_MODEL_VERSION = "bge-small-zh-v1.5"
_MAX_LENGTH = 512  # BERT 最大序列长度


class VectorStore:
    """BGE 嵌入推理 + 向量搜索 + 持久化嵌入缓存。

    启动时从 DB 加载所有已缓存的嵌入向量到内存。
    新增记忆时自动编码并写入 DB 缓存。
    同一内容（SHA256 不变）不会重复编码。

    Usage:
        store = VectorStore("path/to/bge-small-zh-v1.5", db)
        if store.enabled:
            vec = store.encode("用户登录")  # → np.ndarray(512,)
            results = store.search(vec, top_k=10)
        else:
            # 自动降级为 BM25-only
            pass
    """

    def __init__(self, model_path: str, db: "MemoryDatabase"):
        self._enabled = False
        self._model_path = Path(model_path)
        self._db = db
        # 嵌入缓存：memory_id → np.ndarray(512,) — 启动时从 DB 加载
        self._cache: dict = {}

        # ── 逐步检查依赖 ──
        # 任何一步缺失就优雅降级，不报错

        if np is None:
            logger.info("numpy not installed, vector search disabled")
            return

        if not (self._model_path / "model.onnx").exists():
            logger.info("model.onnx not found at %s, vector search disabled", model_path)
            return
        if not (self._model_path / "tokenizer.json").exists():
            logger.info("tokenizer.json not found at %s, vector search disabled", model_path)
            return

        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as e:
            logger.info("onnxruntime or tokenizers not installed, vector search disabled: %s", e)
            return

        # ── 加载 ONNX 模型和分词器 ──
        try:
            self._session = ort.InferenceSession(
                str(self._model_path / "model.onnx"),
                providers=["CPUExecutionProvider"],  # CPU 推理足够快，512 维小模型
            )
            self._tokenizer = Tokenizer.from_file(str(self._model_path / "tokenizer.json"))
            self._enabled = True
        except Exception as e:
            logger.warning("Failed to load ONNX model: %s, vector search disabled", e)
            return

        # 从 DB 加载之前缓存的嵌入向量
        self._load_cache()

    @property
    def enabled(self) -> bool:
        """向量功能是否可用。为 False 时请退化为 BM25-only。"""
        return self._enabled

    # ── 编码：文本 → 向量 ──────────────────────────────────────────────────

    def encode(self, text: str) -> np.ndarray | None:
        """编码单条文本为 512 维 L2 归一化向量。"""
        if not self._enabled:
            return None
        vecs = self.encode_batch([text])
        return vecs[0] if vecs is not None else None

    def encode_batch(self, texts: list[str]) -> np.ndarray | None:
        """批编码多条文本。返回 (N, 512) 的 numpy 数组。

        批处理是 ONNX 推理的优势：N 条文本合并成一个 batch，
        一次推理搞定，比逐条推理快 N 倍（矩阵运算并行化）。
        """
        if not self._enabled:
            return None

        batch_size = len(texts)

        # 初始化三个 BERT 输入张量（全零填充）
        input_ids = np.zeros((batch_size, _MAX_LENGTH), dtype=np.int64)
        attention_mask = np.zeros((batch_size, _MAX_LENGTH), dtype=np.int64)
        token_type_ids = np.zeros((batch_size, _MAX_LENGTH), dtype=np.int64)

        for i, text in enumerate(texts):
            # WordPiece 分词
            encoded = self._tokenizer.encode(text)
            # 预留 2 个位置给 CLS 和 SEP
            ids = encoded.ids[: _MAX_LENGTH - 2]

            # BERT 序列格式：[CLS](101) + tokens + [SEP](102)
            seq = [101] + ids + [102]
            seq_len = min(len(seq), _MAX_LENGTH)

            # 填充到对应行
            input_ids[i, :seq_len] = seq[:seq_len]
            attention_mask[i, :seq_len] = 1  # 1=有效token, 0=padding

        # ONNX 推理
        feed = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
        }
        outputs = self._session.run([_OUTPUT_NAME], feed)
        hidden = outputs[0]  # shape: (batch_size, seq_len, 512)

        # CLS pooling：取每个序列的第一个 token 的向量
        # BGE 模型在预训练时就是用 CLS 做句子表示的
        cls_embeddings = hidden[:, 0, :]  # (batch_size, 512)

        # L2 归一化：让每个向量的模长为 1
        # 归一化后点积 = 余弦相似度（|a|=|b|=1 → a·b = cos(a,b)）
        norms = np.linalg.norm(cls_embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)  # 避免除零（理论不会发生）
        return cls_embeddings / norms

    # ── 嵌入管理（编码 + 缓存 + 持久化）─────────────────────────────────────

    def embed_entry(self, memory_id: str, content: str, force: bool = False) -> None:
        """嵌入一条记忆：编码 → 缓存 → 持久化到 DB。

        SHA256 去重：
          内容没变（hash 相同 + 缓存中有）→ 跳过编码
          传入 force=True 可强制重新编码（如模型升级后）
        """
        if not self._enabled:
            return

        content_hash = hashlib.sha256(content.encode()).hexdigest()[:16]
        existing_hash = self._db.get_embedding_hash(memory_id)

        if not force and existing_hash == content_hash and memory_id in self._cache:
            return  # 内容未变，跳过

        vec = self.encode(content)
        if vec is None:
            return

        self._cache[memory_id] = vec
        # tobytes() 将 numpy 数组转为二进制 BLOB → 写入 SQLite
        self._db.upsert_embedding(memory_id, vec.tobytes(), _MODEL_VERSION)
        self._db.update_embedding_hash(memory_id, content_hash)

    def embed_all(self, entries: list) -> None:
        """启动时批量嵌入所有未缓存的记忆。

        逐条检查 SHA256 hash，只编码内容有变化的条目。
        全部用一次 encode_batch 处理，比单条编码快很多。
        """
        if not self._enabled:
            return

        to_embed: list[tuple[str, str]] = []
        for entry in entries:
            content_hash = hashlib.sha256(entry.content.encode()).hexdigest()[:16]
            existing_hash = self._db.get_embedding_hash(entry.id)
            if existing_hash == content_hash and entry.id in self._cache:
                continue
            to_embed.append((entry.id, entry.content))

        if not to_embed:
            return

        # 解包为两个列表：ids 和 texts
        ids, texts = zip(*to_embed)
        vecs = self.encode_batch(list(texts))
        if vecs is None:
            return

        # 写入缓存和 DB
        for i, mid in enumerate(ids):
            self._cache[mid] = vecs[i]
            self._db.upsert_embedding(mid, vecs[i].tobytes(), _MODEL_VERSION)
            self._db.update_embedding_hash(mid, hashlib.sha256(texts[i].encode()).hexdigest()[:16])

    def get_embedding(self, memory_id: str) -> np.ndarray | None:
        """从内存缓存中获取已编码向量。"""
        return self._cache.get(memory_id)

    # ── 向量搜索 ────────────────────────────────────────────────────────────

    def search(self, query_vec: np.ndarray, top_k: int = 20) -> list[tuple[str, float]]:
        """暴力余弦相似度搜索。

        因为所有向量都 L2 归一化了，余弦相似度 = 点积（dot product）。
        计算 query_vec @ all_vectors → 排序取 top_k。

        返回值：[(memory_id, similarity_score), ...]（按分数降序）

        复杂度：O(N × 512)，N=几千 → 几毫秒。不需要 ANN。
        """
        if not self._cache:
            return []

        ids = list(self._cache.keys())
        # 将所有缓存向量堆叠成矩阵：(N, 512)
        matrix = np.stack([self._cache[mid] for mid in ids])
        # 点积 = 余弦相似度（因为两个向量都已 L2 归一化）
        scores = np.dot(matrix, query_vec)  # (N,)
        # argsort 返回升序索引，[::-1] 反转取降序，[:top_k] 截断
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(ids[i], float(scores[i])) for i in top_indices]

    # ── 内部 ────────────────────────────────────────────────────────────────

    def _load_cache(self) -> None:
        """启动时从 DB 加载所有已缓存的嵌入向量到内存。

        BLOB → np.frombuffer(dtype=np.float32) → 还原为 (512,) 向量。
        """
        rows = self._db.get_all_embeddings()
        for memory_id, blob in rows:
            try:
                self._cache[memory_id] = np.frombuffer(blob, dtype=np.float32)
            except (ValueError, TypeError):
                pass  # 损坏的 BLOB，跳过该条
        if self._cache:
            logger.debug("Loaded %d embeddings from cache", len(self._cache))
