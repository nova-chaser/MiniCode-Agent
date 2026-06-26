"""
核心类型定义 — MiniCode-Lite 整个项目的"共享词汇表"。

为什么集中在这里？
  所有模块都需要这些类型（Agent、调度器、记忆、控制平面...），
  集中定义避免了循环导入，也让类型关系一目了然。

数据流中的三类核心对象：

  1. 模型交互（LLM 通信）
     ToolCall     — LLM 说"我想调这个工具"
     ModelResponse — LLM 的完整回复（文本 + 工具调用 + 思考链）
     ToolResult   — 工具执行结果（反馈给 LLM）

  2. 控制论（系统自调节）
     SystemState  — 当前系统健康状态（错误率、上下文使用率、振荡指数）
     ControlSignal — 控制平面发出的调节指令

  3. 记忆（跨会话持久化）
     MemoryEntry  — 一条记忆记录（内容 + 元数据 + 相关性分数）
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


# === Agent Loop 核心类型 ===

@dataclass
class ToolCall:
    """模型发起的工具调用。

    例：LLM 回复 "我要读文件 a.py"
      → ToolCall(id="call_abc", name="read_file", arguments={"path": "a.py"})
    """
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ModelResponse:
    """统一格式的模型响应（来自不同 API 适配器归一化后）。

    type 有两种：
      "assistant"  — 纯文本回复，没有工具调用
      "tool_calls" — 需要执行工具调用的回复

    reasoning_content:
      DeepSeek V4 在思考模式下会输出"思考链"，必须在下一轮请求中传回。
      其他模型此字段为 None。
    """
    type: Literal["assistant", "tool_calls"]
    content: str | None
    tool_calls: list[ToolCall] | None
    stop_reason: str | None
    reasoning_content: str | None = None  # DeepSeek 思考模式专用


@dataclass
class ToolResult:
    """工具执行结果 — 反馈给 LLM，格式化为 tool role 消息。

    await_user:
      设置为 True 时（ask_user 工具），Agent 主循环暂停，
      等待用户输入后再继续。这是实现 "Human-in-the-loop" 的关键。
    """
    success: bool
    output: str
    tool_name: str
    duration: float = 0.0       # 执行耗时（秒）
    await_user: bool = False    # 是否需要暂停等待用户输入


# === 控制论核心类型 ===

@dataclass
class SystemState:
    """控制平面的输入 — 描述"系统现在怎么样"。

    四个维度：
      error_rate        — 错误率（最近一步中工具调用失败的比例）
      context_usage     — 上下文使用率（0.0 ~ 1.0，越接近 1 越危险）
      step_count        — 当前是第几步（总共执行了多少步）
      oscillation_index — 振荡指数（CV，越高说明系统越不稳定）
    """
    error_rate: float = 0.0
    context_usage: float = 0.0
    step_count: int = 0
    oscillation_index: float = 0.0


@dataclass
class ControlSignal:
    """控制平面的输出 — 告诉调度器"该干什么"。

    两条独立指令：
      force_compaction   — 不管 PID 怎么说，立刻压缩上下文
      adjust_max_steps   — 修改最大步数限制（通常缩小以尽早结束）
    """
    force_compaction: bool = False
    adjust_max_steps: int | None = None


# === 记忆核心类型 ===

@dataclass
class MemoryEntry:
    """一条记忆记录 — 跨会话持久化，用于未来搜索和上下文注入。

    scope 三档：
      user    — 跨所有项目的用户级记忆（如"我喜欢简短回答"）
      project — 当前项目的记忆（如"这个项目用 pytest 测试"）
      local   — 当前工作区的临时记忆（如"刚才修了那个 bug"）

    relevance:
      搜索时由 HybridSearcher 设置，表示该记忆与查询的相关性分数。
      在记忆存储中不持久化（每次搜索结果动态计算）。
    """
    id: str
    content: str
    scope: str           # user / project / local
    tags: list[str]      # 标签列表，如 ["python", "database"]
    source: str          # 来源标记，如 "user_input" / "tool_result"
    timestamp: float     # Unix 时间戳
    author: str = ""
    relevance: float = 0.0  # 搜索相关性分数（0.0 ~ 1.0，越高越相关）


# === ReAct 追踪类型 ===

@dataclass
class ReactStep:
    """ReAct 循环中的单步记录 — Think → Act → Observe。

    每个 step 记录模型在做什么、为什么这样做、结果是什么。
    这些记录用于：
      - CLI 实时展示推理链
      - Session 回放时还原 Agent 决策过程
      - 调试时定位"模型哪一步想错了"
    """
    step: int                           # 步序号（从 1 开始）
    thinking: str = ""                  # 模型的推理文本（纯思考，不含工具调用）
    tool_calls: list[ToolCall] | None = None  # 本步发出的工具调用
    observations: list[str] | None = None     # 工具返回的观察结果
    error_count: int = 0                # 本步失败的工具数
    duration_ms: float = 0.0            # 本步耗时（毫秒）
