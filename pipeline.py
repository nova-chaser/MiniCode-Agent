"""
任务规划器 — 让 LLM 在动手之前先制定执行计划。

设计思路：
  复杂任务（如"给项目加单元测试"）一次性执行容易跑偏。
  Pipeline 让 LLM 先用"规划模式"产生一份 JSON 步骤列表，
  然后 Agent 按步骤顺序执行，每步做完报告进度。

对比"无计划执行"：
  无计划：LLM 边想边做 → 可能第七步才发现第一步方向不对
  有计划：LLM 先全局思考 → 每一步都有明确的预期输出

步骤类型（StepType）：
  READ    — 读文件/搜索（收集信息）
  GENERATE — 生成新内容
  MODIFY  — 修改现有文件
  EXECUTE — 运行命令/测试
  VERIFY  — 验证结果
  ANALYZE — 分析数据/代码

依赖关系（depends_on）：
  步骤可以声明"等 X 做完我才能开始"。
  例如：MODIFY 文件必须等 READ 该文件完成，VERIFY 测试必须等 MODIFY 完成。
  用拓扑排序（Kahn 算法）确定执行顺序，检测循环依赖。

JSON 提取：
  LLM 的回复可能包裹在 ```json ... ``` 中，也可能直接返回裸 JSON。
  _extract_json 处理这两种情况，尽量从回复中提取有效 JSON。
"""

from __future__ import annotations

import json
import logging
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


class StepType(str, Enum):
    """六种步骤类型 — 覆盖编程任务的主要操作"""
    READ = "read"        # 读文件、搜索代码
    GENERATE = "generate" # 生成新文件
    MODIFY = "modify"    # 修改现有文件
    EXECUTE = "execute"  # 运行命令、测试
    VERIFY = "verify"    # 检查结果、验证正确性
    ANALYZE = "analyze"  # 分析代码、数据结构


@dataclass
class Step:
    """计划中的单步 — 包含工具名、参数、依赖关系"""
    id: str
    type: StepType
    description: str = ""
    tool: str = ""          # 工具名，如 "read_file"
    args: dict[str, Any] = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)  # 依赖的步骤 ID 列表


@dataclass
class PipelinePlan:
    """完整的执行计划 — 包含任务描述和步骤列表"""
    task: str
    steps: list[Step] = field(default_factory=list)


# ── 拓扑排序（Kahn 算法）──────────────────────────────────────────────

def _topo_sort(steps: list[Step]) -> list[Step]:
    """按依赖关系排列步骤，同时检测循环依赖。

    Kahn 算法思想（类比课程表问题）：
      1. 计算每个节点的入度（被多少节点依赖）
      2. 从入度为 0 的节点开始（没有前置依赖）
      3. 移除该节点，减少它指向的节点的入度
      4. 重复直到所有节点处理完或遇到循环

    如果不能处理完所有节点 → 存在循环依赖 → 抛出 ValueError。
    """
    in_degree: dict[str, int] = {s.id: 0 for s in steps}
    dependents: dict[str, list[str]] = {s.id: [] for s in steps}

    for s in steps:
        for dep in s.depends_on:
            if dep in in_degree:
                in_degree[s.id] += 1
                dependents[dep].append(s.id)

    # BFS：从入度为 0（没有依赖）的节点开始
    queue: deque[str] = deque(sid for sid, deg in in_degree.items() if deg == 0)
    ordered: list[Step] = []
    id_to_step = {s.id: s for s in steps}

    while queue:
        sid = queue.popleft()
        ordered.append(id_to_step[sid])
        for dep_id in dependents.get(sid, []):
            in_degree[dep_id] -= 1
            if in_degree[dep_id] == 0:
                queue.append(dep_id)

    if len(ordered) != len(steps):
        raise ValueError("Circular dependency detected in plan steps")
    return ordered


# ── JSON 提取 ─────────────────────────────────────────────────────────

def _extract_json(text: str) -> str:
    """从 LLM 回复中提取 JSON 字符串。

    处理三种常见格式：
      1. ```json { ... } ``` — 代码块包裹的 JSON
      2. ``` { ... } ```      — 普通代码块包裹
      3. 裸 JSON                 — 直接以 { 开头
    """
    text = text.strip()
    if "```json" in text:
        start = text.index("```json") + 7
        end = text.rindex("```")
        return text[start:end].strip()
    if "```" in text:
        start = text.index("```") + 3
        end = text.rindex("```")
        return text[start:end].strip()
    if "{" in text and "}" in text:
        start = text.index("{")
        end = text.rindex("}") + 1
        return text[start:end]
    return text


# ── 计划生成 ─────────────────────────────────────────────────────────

def _format_tools(tools_schema: list[dict]) -> str:
    """格式化工具列表为 LLM prompt 中的 - name: description 行。"""
    lines = []
    for t in tools_schema:
        if not isinstance(t, dict):
            continue
        name = t.get("name", "?")
        desc = t.get("description", "")[:120]
        lines.append(f"- {name}: {desc}")
    return "\n".join(lines)


def generate_plan(adapter: Any, tools_schema: list[dict], user_input: str) -> str:
    """调用 LLM 生成 JSON 执行计划。

    流程：
      1. 构造 system prompt（含工具列表 + JSON schema 要求）
      2. 调用 LLM（非流式，不传工具）
      3. 从回复中提取 JSON
      4. 拓扑排序验证依赖关系
      5. 格式化输出人类可读的计划文本
    """
    tools_desc = _format_tools(tools_schema)

    # system prompt 中既列出了可用工具，也给出了 JSON 模板
    system = (
        "You are a task planner. Given a user request and the available tools, "
        "output a JSON execution plan. Reference only real tool names and use "
        "valid arguments. Steps with no dependencies run first.\n\n"
        "Available tools:\n"
        f"{tools_desc}\n\n"
        "Output ONLY a JSON object:\n"
        "```json\n"
        "{\n"
        '  "steps": [\n'
        '    {"id": "1", "type": "read", "description": "...", "tool": "read_file", "args": {"path": "..."}, "depends_on": []},\n'
        '    {"id": "2", "type": "modify", "description": "...", "tool": "write_file", "args": {"path": "...", "content": "..."}, "depends_on": ["1"]},\n'
        '    {"id": "3", "type": "verify", "description": "...", "tool": "run_command", "args": {"command": "..."}, "depends_on": ["2"]}\n'
        "  ]\n"
        "}\n"
        "```\n\n"
        "Rules:\n"
        "- Sequential ids: \"1\", \"2\", \"3\"...\n"
        "- depends_on lists step ids that must finish first\n"
        "- A read step must come before a modify step on the same file\n"
        "- 3-7 steps for most tasks, keep it concise"
    )

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Create an execution plan for: {user_input}"},
    ]

    try:
        raw = adapter.chat(messages, tools=None)  # 不传 tools，只要文本回复
        content = raw.get("content", "")
    except Exception as e:
        logger.warning("Plan generation failed: %s", e)
        return f"Plan generation error: {e}"

    if not content:
        return "Plan generation failed: LLM returned empty response."

    json_str = _extract_json(content)
    if not json_str:
        return f"Could not extract JSON from LLM response. Raw response:\n{content[:500]}"

    try:
        data = json.loads(json_str)
        steps_data = data.get("steps", [])
        if not steps_data:
            return "Plan generation failed: no steps in plan."

        steps = []
        for s in steps_data:
            steps.append(Step(
                id=str(s.get("id", "")),
                type=StepType(s.get("type", "execute")),
                description=s.get("description", ""),
                tool=s.get("tool", ""),
                args=s.get("args", {}),
                depends_on=[str(d) for d in s.get("depends_on", [])],
            ))

        # 拓扑排序验证依赖关系并确定执行顺序
        try:
            ordered = _topo_sort(steps)
        except ValueError as e:
            return f"Plan has a circular dependency: {e}"

        # 格式化输出为人类可读文本
        lines = [
            "Execution Plan",
            "=" * 50,
            f"Task: {user_input}",
            f"Steps: {len(ordered)}",
            "",
        ]
        for step in ordered:
            deps = f" (after step(s) {', '.join(step.depends_on)})" if step.depends_on else ""
            lines.append(f"[{step.id}] {step.type.upper()}{deps}")
            lines.append(f"    {step.description}")
            if step.tool:
                args_preview = json.dumps(step.args, ensure_ascii=False)
                if len(args_preview) > 120:
                    args_preview = args_preview[:120] + "..."
                lines.append(f"    Tool: {step.tool}  Args: {args_preview}")
            lines.append("")

        lines.append("Follow the plan step by step. Report progress as you complete each step.")
        return "\n".join(lines)

    except (json.JSONDecodeError, KeyError) as e:
        logger.warning("Plan JSON parse failed: %s", e)
        return f"Plan generation failed: invalid JSON. {e}"
