"""
Task 工具 — 生成子 Agent 进行并行工作。

这是 MiniCode 的"团队协作"机制的核心：
  主 Agent 通过调用 task 工具，把子任务贴到"公告板"（TeamRegistry）上，
  然后从"人才池"（SubAgentPool）中借一个空闲的子 Agent 来认领并执行。

整个流程类比公司运作：
  1. 发任务   → 你把需求写在白板上（post_task）
  2. 找人     → 从空闲人员池里借一个人（pool.acquire）
  3. 认领     → 那个人在白板上签上自己的名字（claim_task）
  4. 干活     → 子 Agent 独立执行（sub.run）
  5. 交付/失败 → 在白板上标记完成或失败（complete_task / fail_task）
  6. 归还     → 人回到空闲池，等待下一个任务（pool.release）

并行能力：
  Agent 在一轮回复中可以调用多个 task 工具，调度器检测到多个
  CONCURRENCY_SAFE 的调用后，会把它们扔进线程池并发执行。
  所以你可以同时：
    - 一个 Explorer 搜索 "认证相关代码"
    - 一个 Explorer 搜索 "数据库连接代码"
    - 一个 Implementer 修改某个独立文件
  三个子 Agent 并行工作，结果一起返回。
"""

from __future__ import annotations

from typing import Any

from . import ToolCapability, ToolDef


# ── 依赖注入槽位（由 agent.py 在启动时填充）────────────────────────────────

# 这两个变量在模块加载时是 None，agent.py 启动时调用 setup() 注入真正的实例。
# 为什么用依赖注入而非直接 import？
#   agent.py 依赖 task.py（通过 ToolDef），
#   如果 task.py 再 import agent.py → 循环导入。
#   所以让 agent.py 主动注入依赖，task.py 只定义"槽位"。

_registry: Any = None        # TeamRegistry — 公告板，管理任务生命周期
_pool: Any = None            # SubAgentPool — 人才池，管理空闲/忙碌的 Agent


def setup(registry: Any, pool: Any) -> None:
    """注入 TeamRegistry 和 SubAgentPool。启动时由 agent.py 调用一次。"""
    global _registry, _pool
    _registry = registry
    _pool = pool


# ── 角色映射 ─────────────────────────────────────────────────────────────────

from ..agent_team import AgentRole

# 对外暴露的字符串 → 内部枚举。Explorer 只读搜索，Implementer 可以写代码，
# Reviewer 只读审查。每种角色有不同的工具集和权限。
_ROLE_MAP: dict[str, AgentRole] = {
    "explore": AgentRole.EXPLORER,
    "implement": AgentRole.IMPLEMENTER,
    "review": AgentRole.REVIEWER,
}


# ── 执行入口 ─────────────────────────────────────────────────────────────────

def _run(args: dict[str, Any]) -> str:
    """主 Agent 调用 task 工具时，最终执行的就是这个函数。

    参数说明：
      - subagent_type: "explore" | "implement" | "review"
      - description: 子任务描述（自包含，子 Agent 没有主对话的上下文！）

    返回子 Agent 的完整执行结果（字符串）。
    如果出错，返回以 "Error:" 开头的错误描述。
    """
    subagent_type = args.get("subagent_type", "explore")
    description = args.get("description", args.get("prompt", ""))

    if not description.strip():
        return "Error: task 'description' is required."

    # 1. 解析角色
    role = _ROLE_MAP.get(subagent_type)
    if role is None:
        return (
            f"Unknown subagent_type '{subagent_type}'. "
            f"Valid types: {', '.join(_ROLE_MAP)}"
        )

    # 2. 检查依赖是否已注入（agent.py 必须调用过 setup()）
    if _registry is None or _pool is None:
        return "Sub-agent system not initialized. Team registry or pool is missing."

    # 3. 发布任务到公告板（此时还没有人认领）
    task = _registry.post_task(description, required_role=role)

    # 4. 从人才池借一个空闲的 Agent
    # 如果所有 Agent 都忙，acquire 会阻塞等待或超时返回 None
    agent = _pool.acquire(role)
    if agent is None:
        _registry.fail_task(task.task_id, f"No available {role.value} agent")
        return f"Error: no available {role.value} agent (all busy or timed out)."

    # 5. 认领任务 — 把 Agent 的名字签到白板上
    # claim_task 返回 False 说明任务已被别人抢走（并发争用）
    if not _registry.claim_task(task.task_id, agent.agent_id):
        _pool.release(agent)  # 没抢到，归还 Agent
        _registry.fail_task(task.task_id, "Failed to claim task")
        return "Error: failed to claim task (may already be claimed)."

    # 6. 执行 — 子 Agent 在自己的隔离上下文中工作
    # 子 Agent 看不到主对话的历史消息，只有 description 告诉它要做什么
    try:
        from ..sub_agent import SubAgent

        sub = SubAgent(agent, _pool._adapter, _pool._tools, _pool._workspace)
        result = sub.run(description)
        _registry.complete_task(task.task_id, result)
        return result
    except Exception as exc:
        _registry.fail_task(task.task_id, str(exc))
        return f"Sub-agent error: {exc}"
    finally:
        # 7. 无论成功失败，归还 Agent 到空闲池
        _pool.release(agent)


# ── 工具注册 ─────────────────────────────────────────────────────────────────

tool = ToolDef(
    name="task",
    description=(
        "Launch a sub-agent to handle a focused subtask in parallel with others. "
        "Use this when you need to explore multiple code areas simultaneously "
        "or delegate an isolated implementation task. "
        "Call multiple task tools in ONE response to run them concurrently."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "subagent_type": {
                "type": "string",
                "enum": ["explore", "implement", "review"],
                "description": (
                    "explore = read-only search/analysis | "
                    "implement = code changes | "
                    "review = read-only code review"
                ),
            },
            "description": {
                "type": "string",
                "description": (
                    "Self-contained task description for the sub-agent. "
                    "Include WHAT to do and WHERE (file paths). "
                    "The sub-agent has no context from the main conversation."
                ),
            },
        },
        "required": ["subagent_type", "description"],
    },
    run=_run,
    capability=ToolCapability.CONCURRENCY_SAFE,
    # CONCURRENCY_SAFE 而非 DESTRUCTIVE：
    # task 工具本身不直接修改文件，它只是"派发工作"。
    # 子 Agent 内部的写操作由它自己的调度器管理。
    # 多个 task 调用可以并发派发，互不干扰。
)
