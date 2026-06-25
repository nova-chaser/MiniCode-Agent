"""
技能系统 — 从项目/用户目录发现并加载 SKILL.md 文件。

设计思路：
  SKILL.md 是 MiniCode 的"领域知识注入"机制。
  每个技能是一个目录，包含一个 SKILL.md 文件（Markdown 格式）。
  系统启动时扫描所有可用技能，将其名称和摘要注入 system prompt。
  当 LLM 需要某个技能时，调用 load_skill 工具获取完整内容。

搜索顺序（先找到的优先）：
  1. {workspace}/.mini-code/skills/         ← 项目级技能
  2. ~/.mini-code/skills/                   ← 用户级技能
  3. {workspace}/.claude/skills/            ← Claude Code 兼容（项目）
  4. ~/.claude/skills/                      ← Claude Code 兼容（用户）

为什么有 .claude 兼容路径？
  很多用户已经为 Claude Code 配置了技能。
  直接兼容这些路径，无需重复配置。

同名冲突：
  按搜索顺序，先找到的生效。项目级 > 用户级 > 兼容项目级 > 兼容用户级。

惰性加载：
  启动时只加载摘要（名称 + 第一段描述），不加载完整 MD。
  LLM 调用 load_skill 时才读取完整内容。
  这避免了启动时读几十个可能不用的技能文件。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class SkillSummary:
    """技能的"目录条目" — 只含名称和描述，不含完整内容"""
    name: str          # 目录名，如 "python-linting"
    description: str   # SKILL.md 的第一个非标题段落
    path: str          # SKILL.md 完整路径
    source: str        # 来源: "project" | "user" | "compat_project" | "compat_user"


def _extract_description(markdown: str) -> str:
    """从 SKILL.md 提取第一个非标题段落作为摘要。

    算法：按空行分割 → 跳过以 # 开头的块 → 取第一个非标题行。
    去除反引号（`）以避免破坏 system prompt 的格式。
    """
    normalized = markdown.replace("\r\n", "\n")
    paragraphs = [b.strip() for b in normalized.split("\n\n") if b.strip()]
    for block in paragraphs:
        if block.startswith("#"):
            continue  # 跳过标题块
        for line in block.split("\n"):
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                return stripped.replace("`", "")
    return "No description."


def _skill_roots(cwd: Path) -> list[tuple[Path, str]]:
    """返回所有技能搜索根目录，按优先级排序。"""
    home = Path.home()
    return [
        (cwd / ".mini-code" / "skills", "project"),
        (home / ".mini-code" / "skills", "user"),
        (cwd / ".claude" / "skills", "compat_project"),  # Claude Code 兼容
        (home / ".claude" / "skills", "compat_user"),    # Claude Code 兼容
    ]


def discover_skills(cwd: str | Path) -> list[SkillSummary]:
    """扫描所有技能根目录，返回去重后的技能列表。

    去重规则：同名技能以先扫描到的为准（项目级 > 用户级）。
    """
    base = Path(cwd).resolve()
    by_name: dict[str, SkillSummary] = {}

    for root, source in _skill_roots(base):
        if not root.exists():
            continue
        for entry in root.iterdir():
            try:
                if not entry.is_dir():
                    continue
            except OSError:
                continue

            # 每个技能目录必须包含 SKILL.md
            skill_file = entry / "SKILL.md"
            if not skill_file.is_file():
                continue

            try:
                content = skill_file.read_text(encoding="utf-8")
            except OSError:
                continue

            name = entry.name
            # 同名不覆盖（先到先得）
            if name not in by_name:
                by_name[name] = SkillSummary(
                    name=name,
                    description=_extract_description(content),
                    path=str(skill_file),
                    source=source,
                )

    return list(by_name.values())


def load_skill(cwd: str | Path, name: str) -> tuple[str | None, str]:
    """加载指定技能的完整 SKILL.md 内容。

    返回 (content, "") 表示成功，(None, error_message) 表示失败。
    """
    base = Path(cwd).resolve()
    for root, _source in _skill_roots(base):
        skill_file = root / name.strip() / "SKILL.md"
        if skill_file.is_file():
            try:
                content = skill_file.read_text(encoding="utf-8")
                return content, ""
            except OSError as e:
                return None, f"Error reading skill: {e}"
    return None, f"Unknown skill: {name}"


def format_skills_prompt(skills: list[SkillSummary]) -> str:
    """格式化技能列表为 system prompt 注入文本。

    产物示例：
      ## Available Skills
      - python-linting [project]: Run pylint/flake8 on Python files
      - git-hooks [user]: Manage git hooks for this project
    """
    if not skills:
        return ""
    lines = ["## Available Skills", ""]
    for s in skills:
        lines.append(f"- {s.name} [{s.source}]: {s.description}")
    return "\n".join(lines)
