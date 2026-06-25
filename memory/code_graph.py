from __future__ import annotations

import ast
import hashlib
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


_SKIP_DIRS = {
    ".git",
    ".idea",
    ".minicode",
    ".minicode-memory",
    ".minicode-memory-local",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "bge-small-zh-v1.5",
}


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS codegraph_files (
    path TEXT PRIMARY KEY,
    content_hash TEXT NOT NULL,
    indexed_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS codegraph_nodes (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    name TEXT NOT NULL,
    qualified_name TEXT NOT NULL,
    file_path TEXT NOT NULL DEFAULT '',
    start_line INTEGER NOT NULL DEFAULT 0,
    end_line INTEGER NOT NULL DEFAULT 0,
    signature TEXT NOT NULL DEFAULT '',
    docstring TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS codegraph_edges (
    src_id TEXT NOT NULL,
    dst_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    evidence TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (src_id, dst_id, kind, evidence)
);

CREATE INDEX IF NOT EXISTS idx_codegraph_nodes_name
    ON codegraph_nodes(name);

CREATE INDEX IF NOT EXISTS idx_codegraph_nodes_qname
    ON codegraph_nodes(qualified_name);

CREATE INDEX IF NOT EXISTS idx_codegraph_nodes_file
    ON codegraph_nodes(file_path);

CREATE INDEX IF NOT EXISTS idx_codegraph_edges_src
    ON codegraph_edges(src_id, kind);

CREATE INDEX IF NOT EXISTS idx_codegraph_edges_dst
    ON codegraph_edges(dst_id, kind);
"""


@dataclass
class CodeNode:
    id: str
    kind: str
    name: str
    qualified_name: str
    file_path: str
    start_line: int = 0
    end_line: int = 0
    signature: str = ""
    docstring: str = ""
    summary: str = ""


@dataclass
class CodeEdge:
    src_id: str
    dst_id: str
    kind: str
    evidence: str = ""


@dataclass
class PendingCall:
    src: CodeNode
    call_name: str
    line: int


def _node_id(kind: str, qualified_name: str, file_path: str = "") -> str:
    raw = f"{kind}:{qualified_name}:{file_path}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _workspace_db_path(workspace: str | Path) -> Path:
    root = Path(workspace).resolve()
    db_dir = root / ".minicode"
    db_dir.mkdir(parents=True, exist_ok=True)
    return db_dir / "minicode.db"


class CodeGraphStore:
    def __init__(self, workspace: str | Path = "."):
        self.workspace = Path(workspace).resolve()
        self.db_path = _workspace_db_path(self.workspace)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA busy_timeout=5000")
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def get_file_hash(self, path: str) -> str | None:
        row = self.conn.execute(
            "SELECT content_hash FROM codegraph_files WHERE path = ?",
            (path,),
        ).fetchone()
        return row[0] if row else None

    def replace_file_graph(
        self,
        path: str,
        content_hash: str,
        nodes: list[CodeNode],
        edges: list[CodeEdge],
    ) -> None:
        old_ids = [
            row[0]
            for row in self.conn.execute(
                "SELECT id FROM codegraph_nodes WHERE file_path = ?",
                (path,),
            ).fetchall()
        ]

        if old_ids:
            placeholders = ",".join("?" for _ in old_ids)
            self.conn.execute(
                f"DELETE FROM codegraph_edges WHERE src_id IN ({placeholders})",
                old_ids,
            )
            self.conn.execute(
                f"DELETE FROM codegraph_edges WHERE dst_id IN ({placeholders})",
                old_ids,
            )
            self.conn.execute(
                f"DELETE FROM codegraph_nodes WHERE id IN ({placeholders})",
                old_ids,
            )

        self.conn.executemany(
            "INSERT OR REPLACE INTO codegraph_nodes("
            "id, kind, name, qualified_name, file_path, start_line, end_line, "
            "signature, docstring, summary) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    n.id,
                    n.kind,
                    n.name,
                    n.qualified_name,
                    n.file_path,
                    n.start_line,
                    n.end_line,
                    n.signature,
                    n.docstring,
                    n.summary,
                )
                for n in nodes
            ],
        )
        self.conn.executemany(
            "INSERT OR IGNORE INTO codegraph_edges(src_id, dst_id, kind, evidence) "
            "VALUES (?, ?, ?, ?)",
            [(e.src_id, e.dst_id, e.kind, e.evidence) for e in edges],
        )
        self.conn.execute(
            "INSERT OR REPLACE INTO codegraph_files(path, content_hash, indexed_at) "
            "VALUES (?, ?, ?)",
            (path, content_hash, time.time()),
        )
        self.conn.commit()

    def search(self, query: str, limit: int = 12) -> list[dict]:
        terms = _query_terms(query)
        if not terms:
            return []

        clauses = []
        params = []
        for term in terms:
            like = f"%{term}%"
            clauses.append("(name LIKE ? OR qualified_name LIKE ? OR docstring LIKE ? OR summary LIKE ?)")
            params.extend([like, like, like, like])

        rows = self.conn.execute(
            "SELECT kind, name, qualified_name, file_path, start_line, end_line, "
            "signature, docstring, summary "
            "FROM codegraph_nodes "
            f"WHERE {' OR '.join(clauses)}",
            params,
        ).fetchall()

        ranked = sorted(
            (_row_to_dict(r) for r in rows),
            key=lambda item: _rank_node(item, query, terms),
        )
        return ranked[:limit]

    def symbol(self, query: str, limit: int = 8) -> list[dict]:
        return self.search(query, limit)

    def related_files(self, query: str, limit: int = 10) -> list[dict]:
        seeds = [s for s in self.search(query, limit=10) if s["file_path"]]
        file_scores: dict[str, dict] = {}
        for seed in seeds:
            path = seed["file_path"]
            if path:
                file_scores.setdefault(path, {"file_path": path, "score": 0, "reasons": []})
                file_scores[path]["score"] += 3
                file_scores[path]["reasons"].append(f"defines {seed['qualified_name']}")

            node_id = self._find_node_id(seed["qualified_name"], seed["file_path"])
            if not node_id:
                continue
            for row in self.conn.execute(
                "SELECT n.file_path, n.qualified_name, e.kind "
                "FROM codegraph_edges e "
                "JOIN codegraph_nodes n ON n.id = e.src_id "
                "WHERE e.dst_id = ? AND n.file_path != '' "
                "UNION ALL "
                "SELECT n.file_path, n.qualified_name, e.kind "
                "FROM codegraph_edges e "
                "JOIN codegraph_nodes n ON n.id = e.dst_id "
                "WHERE e.src_id = ? AND n.file_path != ''",
                (node_id, node_id),
            ).fetchall():
                path, qname, kind = row
                file_scores.setdefault(path, {"file_path": path, "score": 0, "reasons": []})
                file_scores[path]["score"] += 1
                file_scores[path]["reasons"].append(f"{kind.lower()} {qname}")

        ranked = sorted(file_scores.values(), key=lambda x: (-x["score"], x["file_path"]))
        for item in ranked:
            item["reasons"] = _compact_reasons(item.get("reasons", []))
        return ranked[:limit]

    def impact(self, query: str, limit: int = 8) -> dict:
        symbols = [s for s in self.search(query, limit=limit) if s["file_path"]]
        primary = symbols[0] if symbols else None
        outline = []
        if primary and primary.get("file_path"):
            outline = self.outline(primary["file_path"], limit=40)

        return {
            "query": query,
            "primary": primary,
            "symbols": symbols,
            "callers": self.callers(query, limit=limit),
            "callees": self.callees(query, limit=limit),
            "related_files": self.related_files(query, limit=limit),
            "outline": outline,
        }

    def outline(self, path_or_query: str, limit: int = 80) -> list[dict]:
        path = path_or_query.replace("\\", "/")
        if not path.endswith(".py"):
            matches = self.search(path_or_query, limit=1)
            path = matches[0]["file_path"] if matches else path

        rows = self.conn.execute(
            "SELECT kind, name, qualified_name, file_path, start_line, end_line, "
            "signature, docstring, summary "
            "FROM codegraph_nodes "
            "WHERE file_path = ? AND kind IN ('import', 'class', 'function', 'method') "
            "ORDER BY start_line, "
            "CASE kind WHEN 'import' THEN 0 WHEN 'class' THEN 1 WHEN 'function' THEN 2 "
            "WHEN 'method' THEN 3 ELSE 4 END "
            "LIMIT ?",
            (path, limit),
        ).fetchall()
        return [_row_to_dict(r) for r in rows]

    def callers(self, query: str, limit: int = 12) -> list[dict]:
        return self._linked(query, incoming=True, limit=limit)

    def callees(self, query: str, limit: int = 12) -> list[dict]:
        return self._linked(query, incoming=False, limit=limit)

    def stats(self) -> dict:
        files = self.conn.execute("SELECT COUNT(*) FROM codegraph_files").fetchone()[0]
        nodes = self.conn.execute("SELECT COUNT(*) FROM codegraph_nodes").fetchone()[0]
        edges = self.conn.execute("SELECT COUNT(*) FROM codegraph_edges").fetchone()[0]
        return {"files": files, "nodes": nodes, "edges": edges}

    def _find_node_id(self, qualified_name: str, file_path: str = "") -> str | None:
        row = self.conn.execute(
            "SELECT id FROM codegraph_nodes "
            "WHERE qualified_name = ? AND (? = '' OR file_path = ?) "
            "LIMIT 1",
            (qualified_name, file_path, file_path),
        ).fetchone()
        return row[0] if row else None

    def _linked(self, query: str, incoming: bool, limit: int) -> list[dict]:
        seeds = self.search(query, limit=4)
        out: list[dict] = []
        seen: set[tuple] = set()
        for seed in seeds:
            node_id = self._find_node_id(seed["qualified_name"], seed["file_path"])
            if not node_id:
                continue
            if incoming:
                rows = self.conn.execute(
                    "SELECT n.kind, n.name, n.qualified_name, n.file_path, "
                    "n.start_line, n.end_line, n.signature, n.docstring, n.summary "
                    "FROM codegraph_edges e JOIN codegraph_nodes n ON n.id = e.src_id "
                    "WHERE e.dst_id = ? AND e.kind = 'CALLS' "
                    "ORDER BY CASE WHEN n.file_path != '' THEN 0 ELSE 1 END, "
                    "CASE n.kind WHEN 'class' THEN 0 WHEN 'function' THEN 1 "
                    "WHEN 'method' THEN 2 ELSE 3 END, n.qualified_name LIMIT ?",
                    (node_id, limit),
                ).fetchall()
            else:
                rows = self.conn.execute(
                    "SELECT n.kind, n.name, n.qualified_name, n.file_path, "
                    "n.start_line, n.end_line, n.signature, n.docstring, n.summary "
                    "FROM codegraph_edges e JOIN codegraph_nodes n ON n.id = e.dst_id "
                    "WHERE e.src_id = ? AND e.kind = 'CALLS' "
                    "ORDER BY CASE WHEN n.file_path != '' THEN 0 ELSE 1 END, "
                    "CASE n.kind WHEN 'class' THEN 0 WHEN 'function' THEN 1 "
                    "WHEN 'method' THEN 2 ELSE 3 END, n.qualified_name LIMIT ?",
                    (node_id, limit),
                ).fetchall()
            for row in rows:
                item = _row_to_dict(row)
                key = (item["qualified_name"], item["file_path"])
                if key in seen:
                    continue
                seen.add(key)
                out.append(item)
                if len(out) >= limit:
                    return out
        return out


def _row_to_dict(row) -> dict:
    return {
        "kind": row[0],
        "name": row[1],
        "qualified_name": row[2],
        "file_path": row[3],
        "start_line": row[4],
        "end_line": row[5],
        "signature": row[6],
        "docstring": row[7],
        "summary": row[8],
    }


def _query_terms(query: str) -> list[str]:
    terms: list[str] = []
    current: list[str] = []
    for ch in query.lower():
        if ch.isalnum() or ch == "_":
            current.append(ch)
        else:
            if len(current) >= 3:
                terms.append("".join(current))
            current = []
    if len(current) >= 3:
        terms.append("".join(current))
    stop = {"the", "and", "for", "with", "this", "that", "into", "from", "optimize"}
    result = []
    seen = set()
    for term in terms:
        if term in stop or term in seen:
            continue
        seen.add(term)
        result.append(term)
    return result[:8]


def _rank_node(item: dict, query: str, terms: list[str]) -> tuple:
    haystack = " ".join(
        str(item.get(k, "")).lower()
        for k in ("name", "qualified_name", "docstring", "summary", "file_path")
    )
    score = sum(1 for term in terms if term in haystack)
    exact = item["name"].lower() == query.lower() or item["qualified_name"].lower() == query.lower()
    prefix = item["name"].lower().startswith(query.lower())
    kind_rank = {
        "class": 0,
        "function": 1,
        "method": 2,
        "file": 3,
        "import": 4,
        "external": 5,
    }.get(item["kind"], 6)
    local_rank = 0 if item.get("file_path") else 1
    return (-int(exact), -int(prefix), -score, local_rank, kind_rank, item["qualified_name"])


def _compact_reasons(reasons: list[str], limit: int = 8) -> list[str]:
    compacted = []
    seen = set()
    for reason in reasons:
        if reason in seen:
            continue
        seen.add(reason)
        compacted.append(reason)
        if len(compacted) >= limit:
            break
    return compacted


class CodeGraphIndexer:
    def __init__(self, workspace: str | Path = "."):
        self.workspace = Path(workspace).resolve()
        self.store = CodeGraphStore(self.workspace)

    def index_workspace(self, limit: int | None = None, force: bool = False) -> dict:
        indexed = 0
        skipped = 0
        failed = 0
        visited = 0
        for path in self._iter_python_files():
            if limit is not None and visited >= limit:
                break
            visited += 1
            result = self.index_file(path, force=force)
            if result == "indexed":
                indexed += 1
            elif result == "skipped":
                skipped += 1
            else:
                failed += 1
        stats = self.store.stats()
        stats.update({"visited": visited, "indexed": indexed, "skipped": skipped, "failed": failed})
        return stats

    def index_file(self, path: str | Path, force: bool = False) -> str:
        file_path = Path(path)
        if not file_path.is_absolute():
            file_path = (self.workspace / file_path).resolve()
        if file_path.suffix != ".py" or not file_path.exists():
            return "skipped"
        if not self._is_inside_workspace(file_path):
            return "skipped"

        rel_path = file_path.relative_to(self.workspace).as_posix()
        try:
            source = file_path.read_text(encoding="utf-8")
            content_hash = _hash_text(source)
            if not force and self.store.get_file_hash(rel_path) == content_hash:
                return "skipped"

            tree = ast.parse(source, filename=str(file_path))
            nodes, edges = _AstGraphExtractor(rel_path).extract(tree)
            self.store.replace_file_graph(rel_path, content_hash, nodes, edges)
            return "indexed"
        except Exception:
            return "failed"

    def _iter_python_files(self) -> Iterable[Path]:
        for path in self.workspace.rglob("*.py"):
            if any(part in _SKIP_DIRS for part in path.relative_to(self.workspace).parts):
                continue
            yield path

    def _is_inside_workspace(self, path: Path) -> bool:
        try:
            path.resolve().relative_to(self.workspace)
            return True
        except ValueError:
            return False


class _AstGraphExtractor(ast.NodeVisitor):
    def __init__(self, rel_path: str):
        self.rel_path = rel_path
        self.nodes: list[CodeNode] = []
        self.edges: list[CodeEdge] = []
        self.pending_calls: list[PendingCall] = []
        self.scope: list[CodeNode] = []
        self.defs_by_qname: dict[str, CodeNode] = {}
        self.defs_by_name: dict[str, list[CodeNode]] = {}
        self.file_node = CodeNode(
            id=_node_id("file", rel_path, rel_path),
            kind="file",
            name=Path(rel_path).name,
            qualified_name=rel_path,
            file_path=rel_path,
        )

    def extract(self, tree: ast.AST) -> tuple[list[CodeNode], list[CodeEdge]]:
        self.nodes.append(self.file_node)
        self.scope.append(self.file_node)
        self.visit(tree)
        self.scope.pop()
        self._resolve_pending_calls()
        return self._dedupe_nodes(), self._dedupe_edges()

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._add_import(alias.name, node.lineno)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = "." * node.level + (node.module or "")
        for alias in node.names:
            name = f"{module}.{alias.name}" if module else alias.name
            self._add_import(name, node.lineno)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        qname = self._qualify(node.name)
        class_node = CodeNode(
            id=_node_id("class", qname, self.rel_path),
            kind="class",
            name=node.name,
            qualified_name=qname,
            file_path=self.rel_path,
            start_line=node.lineno,
            end_line=getattr(node, "end_lineno", node.lineno),
            signature=f"class {node.name}",
            docstring=ast.get_docstring(node) or "",
            summary=_summary("class", node.name, ast.get_docstring(node)),
        )
        self._add_node_with_contains(class_node)
        self.scope.append(class_node)
        self.generic_visit(node)
        self.scope.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_Call(self, node: ast.Call) -> None:
        current = self._current_executable()
        if current is not None:
            call_name = _call_name(node.func)
            if call_name:
                self.pending_calls.append(
                    PendingCall(src=current, call_name=call_name, line=getattr(node, "lineno", 0))
                )
        self.generic_visit(node)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        kind = "method" if any(s.kind == "class" for s in self.scope) else "function"
        qname = self._qualify(node.name)
        signature = _signature(node)
        fn_node = CodeNode(
            id=_node_id(kind, qname, self.rel_path),
            kind=kind,
            name=node.name,
            qualified_name=qname,
            file_path=self.rel_path,
            start_line=node.lineno,
            end_line=getattr(node, "end_lineno", node.lineno),
            signature=signature,
            docstring=ast.get_docstring(node) or "",
            summary=_summary(kind, qname, ast.get_docstring(node)),
        )
        self._add_node_with_contains(fn_node)
        self.scope.append(fn_node)
        self.generic_visit(node)
        self.scope.pop()

    def _add_import(self, name: str, line: int) -> None:
        import_node = CodeNode(
            id=_node_id("import", name, self.rel_path),
            kind="import",
            name=name.split(".")[-1],
            qualified_name=name,
            file_path=self.rel_path,
            start_line=line,
            end_line=line,
            summary=f"Imports {name}",
        )
        self.nodes.append(import_node)
        self.edges.append(CodeEdge(self.file_node.id, import_node.id, "IMPORTS", f"line {line}"))

    def _add_node_with_contains(self, node: CodeNode) -> None:
        parent = self.scope[-1] if self.scope else self.file_node
        self.nodes.append(node)
        if node.kind in {"class", "function", "method"}:
            self.defs_by_qname[node.qualified_name] = node
            self.defs_by_name.setdefault(node.name, []).append(node)
        self.edges.append(CodeEdge(parent.id, node.id, "CONTAINS", "ast"))

    def _qualify(self, name: str) -> str:
        parts = [s.name for s in self.scope if s.kind in {"class", "function", "method"}]
        parts.append(name)
        return ".".join(parts)

    def _current_executable(self) -> CodeNode | None:
        for item in reversed(self.scope):
            if item.kind in {"function", "method"}:
                return item
        return None

    def _resolve_pending_calls(self) -> None:
        for call in self.pending_calls:
            target = self._resolve_call(call.src, call.call_name)
            if target is None:
                target = CodeNode(
                    id=_node_id("external", call.call_name),
                    kind="external",
                    name=call.call_name.split(".")[-1],
                    qualified_name=call.call_name,
                    file_path="",
                    summary=f"Referenced call target {call.call_name}",
                )
                self.nodes.append(target)
            self.edges.append(
                CodeEdge(call.src.id, target.id, "CALLS", f"line {call.line}")
            )

    def _resolve_call(self, src: CodeNode, call_name: str) -> CodeNode | None:
        if call_name in self.defs_by_qname:
            return self.defs_by_qname[call_name]

        final_name = call_name.split(".")[-1]

        if call_name.startswith("self."):
            class_name = self._enclosing_class_name(src.qualified_name)
            if class_name:
                method_qname = f"{class_name}.{final_name}"
                if method_qname in self.defs_by_qname:
                    return self.defs_by_qname[method_qname]

        candidates = self.defs_by_name.get(final_name, [])
        if len(candidates) == 1:
            return candidates[0]
        if candidates:
            same_parent = self._same_parent_candidates(src.qualified_name, candidates)
            if len(same_parent) == 1:
                return same_parent[0]
        return None

    def _enclosing_class_name(self, qname: str) -> str:
        parts = qname.split(".")
        if len(parts) >= 2:
            return parts[-2]
        return ""

    def _same_parent_candidates(self, src_qname: str, candidates: list[CodeNode]) -> list[CodeNode]:
        src_parent = src_qname.rsplit(".", 1)[0] if "." in src_qname else ""
        return [
            c for c in candidates
            if (c.qualified_name.rsplit(".", 1)[0] if "." in c.qualified_name else "") == src_parent
        ]

    def _dedupe_nodes(self) -> list[CodeNode]:
        result: dict[str, CodeNode] = {}
        for node in self.nodes:
            result[node.id] = node
        return list(result.values())

    def _dedupe_edges(self) -> list[CodeEdge]:
        result: dict[tuple[str, str, str, str], CodeEdge] = {}
        for edge in self.edges:
            result[(edge.src_id, edge.dst_id, edge.kind, edge.evidence)] = edge
        return list(result.values())


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args = []
    all_args = list(node.args.posonlyargs) + list(node.args.args)
    args.extend(a.arg for a in all_args)
    if node.args.vararg:
        args.append("*" + node.args.vararg.arg)
    args.extend(a.arg for a in node.args.kwonlyargs)
    if node.args.kwarg:
        args.append("**" + node.args.kwarg.arg)
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    return f"{prefix} {node.name}({', '.join(args)})"


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _call_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    if isinstance(node, ast.Call):
        return _call_name(node.func)
    return ""


def _summary(kind: str, name: str, docstring: str | None) -> str:
    if docstring:
        return docstring.strip().splitlines()[0][:240]
    return f"{kind.title()} {name}"


def index_python_file(path: str | Path, workspace: str | Path = ".", force: bool = False) -> str:
    return CodeGraphIndexer(workspace).index_file(path, force=force)


def ensure_workspace_index(
    workspace: str | Path = ".",
    limit: int | None = None,
    force: bool = False,
) -> dict:
    return CodeGraphIndexer(workspace).index_workspace(limit=limit, force=force)
