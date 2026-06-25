"""Code review tool — AST-based Python quality analysis.

Checks: unused imports, magic numbers, missing docstrings, long functions.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from . import ToolCapability, ToolDef


def _check_unused_imports(tree: ast.AST, lines: list[str]) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    imports: dict[str, dict[str, Any]] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.asname or alias.name
                imports[name] = {"lineno": node.lineno}
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                name = alias.asname or alias.name
                if name != "*":
                    imports[name] = {"lineno": node.lineno}

    for name, info in imports.items():
        used = False
        for i, line in enumerate(lines, 1):
            if i == info["lineno"]:
                continue
            if line.startswith(("import ", "from ")):
                continue
            if name in line:
                used = True
                break
        if not used:
            issues.append({
                "severity": "warning",
                "message": f"Import '{name}' is never used",
                "line": info["lineno"],
            })
    return issues


def _check_magic_numbers(tree: ast.AST) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            if node.value in (0, 1, -1, 0.0, 1.0, -1.0):
                continue
            if isinstance(node, ast.Constant) and isinstance(getattr(node, "parent", None), ast.Expr):
                continue
            issues.append({
                "severity": "info",
                "message": f"Magic number '{node.value}' - consider a named constant",
                "line": getattr(node, "lineno", 0),
            })
    return issues[:10]


def _check_docstrings(tree: ast.AST) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not ast.get_docstring(node):
                kind = "Class" if isinstance(node, ast.ClassDef) else "Function"
                issues.append({
                    "severity": "info",
                    "message": f"{kind} '{node.name}' has no docstring",
                    "line": node.lineno,
                })
    return issues[:10]


def _check_long_functions(tree: ast.AST) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if hasattr(node, "end_lineno"):
                length = node.end_lineno - node.lineno
                if length > 50:
                    issues.append({
                        "severity": "warning",
                        "message": f"Function '{node.name}' is {length} lines - consider splitting",
                        "line": node.lineno,
                    })
    return issues


def _review_file(path: Path, checks: str) -> list[dict[str, Any]]:
    try:
        content = path.read_text(encoding="utf-8")
        tree = ast.parse(content, filename=str(path))
    except (SyntaxError, UnicodeDecodeError):
        return []

    lines = content.split("\n")
    all_issues: list[dict[str, Any]] = []

    if checks in ("all", "imports"):
        all_issues.extend(_check_unused_imports(tree, lines))
    if checks in ("all", "style"):
        all_issues.extend(_check_magic_numbers(tree))
        all_issues.extend(_check_docstrings(tree))
    if checks in ("all", "complexity"):
        all_issues.extend(_check_long_functions(tree))

    for issue in all_issues:
        issue["file"] = str(path)

    return all_issues


def _run(args: dict[str, Any]) -> str:
    path_str = args.get("path", ".")
    checks = args.get("checks", "all")

    if checks not in ("all", "imports", "style", "complexity"):
        return "Error: 'checks' must be one of: all, imports, style, complexity"

    target = Path(path_str)
    if not target.exists():
        return f"Error: path not found: {path_str}"

    py_files: list[Path] = []
    if target.is_file():
        if target.suffix == ".py":
            py_files.append(target)
    else:
        for file_path in target.rglob("*.py"):
            if any(p in file_path.parts for p in (".git", "__pycache__", "venv", "env", ".tox", "node_modules")):
                continue
            py_files.append(file_path)

    if not py_files:
        return "No Python files found to review."

    all_issues: list[dict[str, Any]] = []
    files_reviewed = 0
    for pf in py_files:
        issues = _review_file(pf, checks)
        if issues:
            all_issues.extend(issues)
        files_reviewed += 1

    severity_order = {"error": 0, "warning": 1, "info": 2}
    all_issues.sort(key=lambda x: severity_order.get(x["severity"], 3))

    lines_out: list[str] = [
        "Code Review Result",
        "=" * 50,
        f"Files reviewed: {files_reviewed}",
        f"Issues found:   {len(all_issues)}",
        "",
    ]

    for label, sev in [("Warnings", "warning"), ("Info", "info")]:
        items = [i for i in all_issues if i["severity"] == sev]
        if items:
            prefix = "W:" if sev == "warning" else "I:"
            lines_out.append(f"{prefix} {label} ({len(items)}):")
            for issue in items[:12]:
                lines_out.append(f"  L{issue.get('line', '?')}  {issue['file']}")
                lines_out.append(f"       {issue['message']}")
            lines_out.append("")

    if not all_issues:
        lines_out.append("No issues found.")

    return "\n".join(lines_out)


tool = ToolDef(
    name="code_review",
    description=(
        "Review Python code quality using AST analysis. "
        "Checks: 'imports' (unused imports), 'style' (magic numbers, missing docstrings), "
        "'complexity' (long functions >50 lines). Default: 'all'."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "File or directory path to review (default: current directory)",
            },
            "checks": {
                "type": "string",
                "enum": ["all", "imports", "style", "complexity"],
                "description": "Types of checks to run (default: all)",
            },
        },
        "required": [],
    },
    run=_run,
    capability=ToolCapability.READ_ONLY,
)
