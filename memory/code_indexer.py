"""
代码符号索引器 — 用 Python AST 解析源码，提取函数/类/方法元数据。

这是"代码记忆"功能的核心。当 Agent 写入 .py 文件后，
自动解析文件中的符号（函数、类、方法），存入 code_symbols 表。
后续 Agent 可以通过 search_symbols("login") 快速定位代码位置。

为什么用 AST 而非正则？
  - 正则匹配 "def xxx" 无法处理装饰器、异步函数、嵌套定义
  - AST 是 Python 内置模块，零依赖
  - ast.parse → walk nodes → 精确提取每个 FunctionDef/ClassDef 的
    名称、签名、docstring、行号

提取的符号类型：
  - function: 顶层 def / async def
  - class: 顶层 class
  - method: 类内部的 def / async def
  - module: （暂不提取，留作扩展）

内存 ID 策略：
  每个文件用一个"合成"的 memory_id（文件路径的 MD5 前 12 位）。
  这样同一个文件多次索引会覆盖旧符号（通过 INSERT OR IGNORE）。
  删除文件 → 手动调用 delete 清理对应记录。

触发时机：
  当 write_file 写入 .py 文件时，MemoryStore 自动调用 index_code_file()。
  由环境变量 MINICODE_CODE_MEMORY_ENABLED=1 控制开关（默认关闭）。
"""

from __future__ import annotations

import ast
import logging
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .database import MemoryDatabase

logger = logging.getLogger(__name__)


class CodeIndexer:
    """基于 AST 的 Python 代码符号提取器和索引器。

    Usage:
        indexer = CodeIndexer(db)
        indexer.index_file("src/auth.py")
        results = indexer.search_symbols("login")
    """

    def __init__(self, db: "MemoryDatabase"):
        self._db = db

    def extract_symbols(self, file_path: str) -> list[dict]:
        """解析一个 Python 文件，提取所有顶层函数、类和类方法。

        返回 dict 列表，每个 dict 包含：
          symbol_name   — 函数/类名
          symbol_type   — "function" | "class" | "method"
          signature     — 如 "def login(username: str, password: str)"
          docstring     — 文档字符串（可能为空）
          file_path     — 文件完整路径
          line_number   — 定义行号

        非 .py 文件、读取失败、语法错误 → 返回空列表
        """
        path = Path(file_path)
        if path.suffix != ".py":
            return []

        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return []

        try:
            tree = ast.parse(source)
        except SyntaxError:
            return []

        symbols: list[dict] = []

        # ast.iter_child_nodes(tree) 只遍历顶层的直接子节点
        # 跳过 Module 自身，直接看内部有哪些 def/class
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                sym = self._extract_func(node, file_path)
                if sym:
                    symbols.append(sym)

            elif isinstance(node, ast.ClassDef):
                sym = self._extract_class(node, file_path)
                if sym:
                    symbols.append(sym)
                # 递归类体：提取类中定义的方法
                for body_node in node.body:
                    if isinstance(body_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        method = self._extract_func(body_node, file_path, is_method=True)
                        if method:
                            symbols.append(method)

        return symbols

    def index_file(self, file_path: str) -> int:
        """从 .py 文件中提取符号并存入数据库。返回索引的符号数量。"""
        symbols = self.extract_symbols(file_path)
        if not symbols:
            return 0

        # 用文件路径的 hash 作为合成 memory_id
        memory_id = _file_hash(file_path)

        for sym in symbols:
            self._db.add_code_symbol(
                memory_id=memory_id,
                symbol_name=sym["symbol_name"],
                symbol_type=sym["symbol_type"],
                signature=sym.get("signature", ""),
                docstring=sym.get("docstring", "") or "",
                file_path=sym["file_path"],
                line_number=sym["line_number"],
            )

        logger.debug("Indexed %d symbols from %s", len(symbols), file_path)
        return len(symbols)

    def search_symbols(self, query: str, limit: int = 10) -> list[dict]:
        """搜索已索引的代码符号（按名称或 docstring 子串匹配）。"""
        return self._db.search_symbols(query, limit)

    # ── 内部辅助 ────────────────────────────────────────────────────────────

    def _extract_func(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef,
        file_path: str, is_method: bool = False
    ) -> dict | None:
        """从 FunctionDef AST 节点提取函数信息。

        构建签名示例：
          def login(username: str, password: str) → "def login(username: str, password: str)"

        类型注解通过 ast.unparse 还原（Python 3.9+）。
        """
        name = node.name

        # 构建参数列表
        args = []
        for arg in node.args.args:
            arg_str = arg.arg
            if arg.annotation:
                arg_str += f": {ast.unparse(arg.annotation)}"
            args.append(arg_str)

        sig = f"def {name}({', '.join(args)})"
        doc = ast.get_docstring(node) or ""
        sym_type = "method" if is_method else "function"

        return {
            "symbol_name": name,
            "symbol_type": sym_type,
            "signature": sig,
            "docstring": doc,
            "file_path": file_path,
            "line_number": node.lineno,
        }

    def _extract_class(self, node: ast.ClassDef, file_path: str) -> dict | None:
        """从 ClassDef AST 节点提取类信息。

        构建签名示例：
          class LoginManager(BaseAuth, Logger) → "class LoginManager(BaseAuth, Logger)"
        """
        bases = [ast.unparse(b) for b in node.bases] if node.bases else []
        sig = f"class {node.name}"
        if bases:
            sig += f"({', '.join(bases)})"
        doc = ast.get_docstring(node) or ""

        return {
            "symbol_name": node.name,
            "symbol_type": "class",
            "signature": sig,
            "docstring": doc,
            "file_path": file_path,
            "line_number": node.lineno,
        }


def _file_hash(file_path: str) -> str:
    """生成文件路径的 MD5 前 12 位，用作合成 memory_id。"""
    import hashlib
    return hashlib.md5(str(Path(file_path).resolve()).encode()).hexdigest()[:12]
