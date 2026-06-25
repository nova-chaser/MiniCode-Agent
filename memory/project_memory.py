from __future__ import annotations

from pathlib import Path


DEFAULT_PROJECT_MEMORY = """# Project Memory

Use this file to record stable project facts, architecture decisions, conventions,
and business rules that should travel with the repository.

## Examples

- Tool execution must go through the scheduler and permission review path.
- Risky local operations require human confirmation.
- CodeGraph is used to reduce blind file search before code edits.
"""


class ProjectMemory:
    """Repository-scoped memory stored as Markdown inside the workspace."""

    def __init__(self, workspace: str | Path = "."):
        self.workspace = Path(workspace).resolve()
        self.path = self.workspace / ".minicode-memory" / "project.md"

    def ensure(self) -> None:
        if self.path.exists():
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(DEFAULT_PROJECT_MEMORY, encoding="utf-8")

    def read(self) -> str:
        self.ensure()
        return self.path.read_text(encoding="utf-8")

    def append_fact(self, text: str, section: str = "## Auto-Captured Facts") -> bool:
        """Append a stable project fact if it is not already present."""
        fact = _clean_fact(text)
        if not fact:
            return False

        self.ensure()
        existing = self.path.read_text(encoding="utf-8")
        if _normalize(fact) in {_normalize(line.lstrip("-").strip()) for line in existing.splitlines()}:
            return False

        if section not in existing:
            prefix = "" if existing.endswith("\n") else "\n"
            existing = existing + prefix + "\n" + section + "\n\n"

        text_out = existing
        if not text_out.endswith("\n"):
            text_out += "\n"
        text_out += f"- {fact}\n"
        self.path.write_text(text_out, encoding="utf-8")
        return True

    def capture_from_interaction(self, user_input: str, response: str) -> list[str]:
        """Conservatively persist project facts from a completed interaction."""
        facts = _derive_project_facts(user_input, response)
        captured = []
        for fact in facts:
            if self.append_fact(fact):
                captured.append(fact)
        return captured

    def relevant_lines(self, query: str, limit: int = 8) -> list[str]:
        text = self.read()
        query_terms = _terms(query)
        scored: list[tuple[int, int, str]] = []
        for idx, raw in enumerate(text.splitlines()):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            line = line.lstrip("-").strip()
            line_terms = _terms(line)
            score = len(query_terms & line_terms)
            if score > 0 or line.startswith("-"):
                scored.append((score, -idx, line))
        scored.sort(reverse=True)
        return [line for _, _, line in scored[:limit]]


def _terms(text: str) -> set[str]:
    current = []
    terms = set()
    for ch in text.lower():
        if ch.isalnum() or ch == "_":
            current.append(ch)
        else:
            if len(current) >= 2:
                terms.add("".join(current))
            current = []
    if len(current) >= 2:
        terms.add("".join(current))
    return terms


def _derive_project_facts(user_input: str, response: str) -> list[str]:
    user = " ".join(user_input.strip().split())
    resp = response.strip()
    if not user or _looks_failed(resp):
        return []

    facts: list[str] = []

    explicit_rule = _is_explicit_project_rule(user)
    if explicit_rule:
        facts.append(f"Project rule/decision: {user[:220]}")

    if not explicit_rule and _looks_like_stable_change(user, resp):
        facts.append(f"Implemented project capability: {user[:220]}")

    return facts[:2]


def _is_explicit_project_rule(text: str) -> bool:
    lowered = text.lower()
    if any(term in lowered for term in (
        "project memory",
        "project-level memory",
        "codegraph",
        "architecture",
        "convention",
        "design decision",
        "project rule",
        "from now on",
        "always",
        "never",
        "must",
    )):
        return True
    if any(term in text for term in (
        "项目级",
        "项目记忆",
        "代码图谱",
        "架构",
        "设计决策",
        "项目约定",
        "规则",
        "以后",
        "必须",
        "不要",
    )):
        return True
    keywords = [
        "记住",
        "以后",
        "项目约定",
        "约定",
        "规则",
        "原则",
        "必须",
        "不要",
        "统一",
        "设计决策",
        "架构决策",
        "project rule",
        "convention",
        "design decision",
        "architecture decision",
        "from now on",
        "always",
        "never",
    ]
    return any(k in lowered or k in text for k in keywords)


def _looks_like_stable_change(user_input: str, response: str) -> bool:
    user_keywords = [
        "实现",
        "新增",
        "添加",
        "接入",
        "重构",
        "完善",
        "优化",
        "规则",
        "机制",
        "架构",
        "记忆",
        "图谱",
        "路由",
        "权限",
        "沙箱",
        "回滚",
        "测试",
        "implement",
        "add",
        "integrate",
        "refactor",
        "memory",
        "router",
        "sandbox",
        "rollback",
    ]
    response_markers = [
        "已",
        "完成",
        "新增",
        "实现",
        "修改",
        "updated",
        "added",
        "implemented",
        "done",
        "completed",
    ]
    user_hit = any(k in user_input.lower() or k in user_input for k in user_keywords)
    response_hit = any(k in response.lower() or k in response for k in response_markers)
    return user_hit and response_hit


def _looks_failed(response: str) -> bool:
    lowered = response.lower()
    failure_markers = [
        "error:",
        "configuration error",
        "api error",
        "network error",
        "reached maximum steps",
        "failed",
        "失败",
        "报错",
    ]
    return any(marker in lowered or marker in response for marker in failure_markers)


def _clean_fact(text: str) -> str:
    fact = " ".join(text.strip().split())
    fact = fact.lstrip("-").strip()
    if len(fact) < 12:
        return ""
    return fact[:260]


def _normalize(text: str) -> str:
    return "".join(ch.lower() for ch in text if ch.isalnum())
