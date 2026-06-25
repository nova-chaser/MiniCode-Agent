"""
MiniCode-Lite Agent 主循环

整体架构：
  main.py (CLI) → run_agent() → [LLM调用 ⇄ 工具执行] → 返回结果

一次 run_agent() 调用 = 一次完整的"用户输入 → 最终回复"，中间可能经历多轮
"模型发出工具调用 → 执行工具 → 模型收到结果继续思考" 的循环。

设计原则：
  - 零外部 LLM SDK 依赖（只用 urllib.request）
  - 所有组件可插拔（通过 Feature Flag + try/except 懒加载）
  - 错误不中止 — 能降级就降级，能重试就重试
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from .config import Config, detect_provider, is_enabled, load_config
from .model import create_adapter
from .model.base import ModelAdapter
from .core_types import ModelResponse, ToolCall, ToolResult
from .tools import ToolRegistry
from .tools.scheduler import ToolScheduler
from .memory import MemoryStore, MemoryInjector
from .control_plane import ControlPlane
from .intelligence import ErrorClassifier, NudgeGenerator

logger = logging.getLogger(__name__)

# ============================================================================
# 单例资源：MCP 管理器和 Sub-Agent 池在进程生命周期内只初始化一次
# 原因：这些资源的初始化成本高（启动子进程、建立连接），且跨轮对话复用。
# 使用模块级全局变量 + is not None 守卫实现惰性单例。
# ============================================================================

_mcp_manager: Any = None
_team_registry: Any = None
_team_pool: Any = None


def _init_mcp(registry: ToolRegistry) -> None:
    """惰性初始化 MCP（Model Context Protocol）外部工具服务器。

    MCP 允许接入外部工具进程（如 Node/Python 脚本），通过 JSON-RPC over stdio 通信。
    只在第一次调用时启动，后续调用直接复用已启动的进程。
    """
    global _mcp_manager
    if _mcp_manager is not None:
        return
    try:
        from .mcp import McpToolManager
        from .mcp.registry import is_mcp_enabled

        if not is_mcp_enabled():
            return

        manager = McpToolManager(registry)
        configs = McpToolManager.load_config()
        if configs:
            count = manager.start_all(configs)
            if count > 0:
                print(f"[MCP] Registered {count} tool(s) from {len(configs)} server(s)")
        _mcp_manager = manager
    except Exception as e:
        logger.warning("MCP init skipped: %s", e)
        _mcp_manager = None


def shutdown_mcp() -> None:
    """进程退出时关闭所有 MCP 子进程"""
    global _mcp_manager
    if _mcp_manager is not None:
        try:
            _mcp_manager.stop_all()
        except Exception as e:
            logger.warning("MCP shutdown error: %s", e)
        finally:
            _mcp_manager = None


def _init_team(registry: ToolRegistry, adapter: Any, workspace: str) -> None:
    """惰性初始化 Sub-Agent 团队池。

    团队包含 4 个子 Agent：2 个 Explorer（只读工具）、1 个 Implementer（全部工具）、
    1 个 Reviewer（只读工具）。通过线程池 + Condition 实现阻塞式角色匹配。
    """
    global _team_registry, _team_pool
    if _team_pool is not None:
        return
    try:
        from .agent_team import get_team_registry
        from .sub_agent import SubAgentPool
        from .tools.task import setup as task_setup

        _team_registry = get_team_registry()
        _team_pool = SubAgentPool(_team_registry, adapter, registry, workspace)
        _team_pool.start()
        task_setup(_team_registry, _team_pool)
        print(f"[Team] {len(_team_pool._pool)} sub-agents ready")
    except Exception as e:
        logger.warning("Team init skipped: %s", e)
        _team_registry = None
        _team_pool = None


def shutdown_team() -> None:
    """进程退出时关闭所有 Sub-Agent 线程"""
    global _team_registry, _team_pool
    if _team_pool is not None:
        try:
            _team_pool.shutdown()
        except Exception as e:
            logger.warning("Team shutdown error: %s", e)
        finally:
            _team_pool = None
            _team_registry = None


# ============================================================================
# Agent 主函数
# ============================================================================

def run_agent(user_input: str, session: Any = None) -> str:
    """执行一次完整的 Agent 对话。

    核心流程：
      初始化 → 模型路由 → 构建提示词 → 进入主循环:
        ┌─ ControlPlane.step_start() — 上下文压缩
        ├─ LLM 调用（流式/非流式）
        ├─ [如果是文字回复] → 返回结果
        ├─ [如果是工具调用] → 调度执行 → 收集结果 → 错误分类 → 继续循环
        ├─ [如果是空回复] → 重试最多 2 次（注入 Nudge 提示）
        └─ ControlPlane.step_end() — 控制反馈 + 故障自愈
    """

    cfg = load_config()

    # ── 模型路由 — 根据任务复杂度自动切换模型大小 ──
    # 只在首次对话时路由；session resume 时保留原模型避免切换感
    # 如果用户显式设置了 MINICODE_MODEL 环境变量，跳过路由（尊重用户选择）
    if session is None and is_enabled("MINICODE_MODEL_ROUTING", True):
        if not os.environ.get("MINICODE_MODEL"):
            try:
                from .router import ModelRouter
                router = ModelRouter(cfg.model, cfg.provider)
                if ModelRouter.needs_routing(cfg.model):
                    decision = router.route(user_input)
                    if decision.model != cfg.model:
                        cfg.model = decision.model
                        cfg.provider = detect_provider(decision.model)
            except Exception as e:
                logger.warning("Router skipped: %s", e)

    try:
        adapter = create_adapter(cfg)
    except ValueError as e:
        return f"Configuration error: {e}"

    if session is not None and hasattr(session, "model") and not session.model:
        session.model = cfg.model

    # ── 工具系统初始化 ──
    # auto_discover() 扫描 tools/ 目录，自动注册所有导出 tool = ToolDef(...) 的模块
    registry = ToolRegistry()
    count = registry.auto_discover()
    logger.debug("Auto-discovered %d tool(s)", count)

    # MCP：可选的第三方工具服务器接入
    _init_mcp(registry)
    tools_schema = registry.list()

    # plan_task 工具需要在运行时注入 adapter + schema，因为它自己会调 LLM
    try:
        from .tools.plan_task import setup as plan_task_setup
        plan_task_setup(adapter, tools_schema)
    except Exception:
        pass

    # Sub-Agent 团队：可选的并行 Agent 协作
    _init_team(registry, adapter, cfg.workspace)

    # ── Skills 系统 ──
    # 从文件系统发现 SKILL.md 文件，启动时只注入摘要（名称+描述），
    # LLM 按需通过 load_skill 工具获取完整内容 — 类似"目录→正文"的懒加载
    skills_prompt = ""
    if is_enabled("MINICODE_SKILLS_ENABLED", True):
        try:
            from .skills import discover_skills, format_skills_prompt
            from .tools.load_skill import setup as load_skill_setup

            discovered = discover_skills(cfg.workspace)
            if discovered:
                load_skill_setup(cfg.workspace)
                skills_prompt = format_skills_prompt(discovered)
        except Exception as e:
            logger.warning("Skills init skipped: %s", e)

    # ── 权限审查器 ──
    # 在执行危险操作前通过 CLI 交互确认，支持 y/a/n/d 四级决策 + 持久化存储
    from .permissions import PermissionReviewer
    reviewer = PermissionReviewer(cfg.workspace, cfg.user_id)

    # ── 记忆系统 ──
    # 三层存储：user（跨项目）→ project（版本控制）→ local（私有）
    # 搜索：BM25 关键词 + BGE 语义向量混合检索（向量需模型文件，缺依赖时降级为纯 BM25）
    store = MemoryStore(cfg.workspace, cfg.user_id)
    store.initialize()
    injector = MemoryInjector(store)

    # ── Control Plane — 控制论驱动的上下文管理 ──
    # 双回路 PID：内环按步检查上下文水位、触发压缩；外环根据全局错误率调谐参数
    orch = ControlPlane()

    # Session 感知的返回包装器 — 每个退出点都需更新 session.messages
    def _exit(msg: str) -> str:
        if session is not None:
            session.messages = messages
        return msg

    # ── 构建初始消息 ──
    # 首次对话：构建 system prompt + 注入相关记忆 + skills 摘要
    # 恢复会话：重用已有消息历史，检查是否需要补充 skills 信息
    if session is not None and getattr(session, "messages", []):
        messages = session.messages + [{"role": "user", "content": user_input}]
        if skills_prompt and messages and messages[0].get("role") == "system":
            if "## Available Skills" not in messages[0].get("content", ""):
                messages[0]["content"] += "\n" + skills_prompt
    else:
        memory_context = injector.inject(user_input)
        messages = _build_messages(user_input, memory_context, skills_prompt)

    step = 0
    error_count = 0          # 累计工具执行失败次数
    empty_retries = 0        # 连续空响应的重试计数
    classified_errors: list = []

    # ════════════════════════════════════════════════════════════════
    #  Agent 主循环
    #  每轮迭代：压缩 → 调模型 → 解析响应 → (返回 | 执行工具 → 继续)
    # ════════════════════════════════════════════════════════════════
    while step < cfg.max_steps:
        step += 1

        # 进入步前检查：预算压缩 + PID 上下文水位检查
        messages = orch.step_start(messages)

        try:
            response = _safe_call_llm(adapter, messages, tools_schema, cfg)
        except ConnectionError as e:
            msg = f"Network error: {e}"
            _save_interaction(store, user_input, msg)
            return _exit(msg)
        except Exception as e:
            msg = f"API error: {e}"
            _save_interaction(store, user_input, msg)
            return _exit(msg)

        # ── 情况 1：模型直接回复文本（对话结束）──
        if response.type == "assistant":
            if response.content and response.content.strip():
                # 将 assistant 回复写入消息历史（不然 session 只存了 user 没存 AI）
                messages.append({"role": "assistant", "content": response.content})
                # 步后检查：反馈 + 自愈 + 监督记录
                cfg.max_steps = orch.step_end(
                    step, error_count, cfg.max_steps, messages,
                    classified_errors=classified_errors,
                )
                _save_interaction(store, user_input, response.content)
                if cfg.stream:
                    print()
                    return _exit("")
                return _exit(response.content)

            # 模型返回空内容 — 可能是思考了但没有输出，重试最多 2 次
            empty_retries += 1
            if empty_retries <= 2:
                # NudgeGenerator 根据错误分类生成针对性的重试提示
                if classified_errors:
                    last = classified_errors[-1]
                    nudge = NudgeGenerator.generate(last, error_count)
                else:
                    nudge = (
                        "Continue with concrete tool calls or provide a final answer. "
                        "Do not explain what you plan to do."
                    )
                messages.append({"role": "user", "content": nudge})
                continue

            msg = _build_fallback(step, error_count)
            _save_interaction(store, user_input, msg)
            return _exit(msg)

        # ── 情况 2：模型发出工具调用 — 调度执行 ──
        if response.type == "tool_calls" and response.tool_calls:
            empty_retries = 0

            # ToolScheduler：按能力标签分离并发/串行，权限审查前置
            scheduler = ToolScheduler(registry, permission_reviewer=reviewer)
            results = scheduler.execute_all(response.tool_calls)

            # 将 assistant 消息（含所有 tool_calls + DeepSeek 的 reasoning_content）
            # 和所有 tool_result 消息按顺序加入对话历史
            messages.append(_assistant_tool_msg(response))

            for tc, result in zip(response.tool_calls, results):
                if not result.success:
                    error_count += 1
                    # ErrorClassifier 用正则将错误归类到 6 种模式之一
                    classified = ErrorClassifier.classify(result.output, tc.name)
                    classified_errors.append(classified)
                messages.append(_tool_result_msg(tc.id, tc.name, result.output))

            # ask_user 工具：暂停循环等待用户输入（人机交互的唯一入口）
            for result in results:
                if result.await_user:
                    print(f"\n[Agent] {result.output}")
                    try:
                        answer = input("> ").strip()
                    except (KeyboardInterrupt, EOFError):
                        answer = ""
                    messages.append({"role": "user", "content": answer})
                    break

            # 自适应并发：错误多 → 降低并发防止雪崩；错误少 → 恢复并发提升效率
            if step > 0:
                error_rate = error_count / step
                scheduler.adjust_max_workers(error_rate)

            cfg.max_steps = orch.step_end(
                step, error_count, cfg.max_steps, messages,
                classified_errors=classified_errors,
            )

    msg = f"Reached maximum steps ({cfg.max_steps})."
    _save_interaction(store, user_input, msg)
    return _exit(msg)


# ========== 内部辅助函数 ==========


def _build_messages(
    user_input: str, memory_context: str = "", skills_prompt: str = ""
) -> list[dict[str, Any]]:
    """构建初始消息列表 — 系统提示 + 技能摘要 + 记忆上下文 + 用户输入"""
    system = (
        "You are MiniCode-Lite, a coding assistant. "
        "Follow the user's instructions carefully. "
        "When you need to perform an action, use the available tools. "
        "When the task is complete, provide a final answer."
    )
    if skills_prompt:
        system += "\n" + skills_prompt
    if memory_context:
        system += "\n\n" + memory_context
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user_input},
    ]


def _safe_call_llm(
    adapter: ModelAdapter,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    cfg: Config,
) -> ModelResponse:
    """调用 LLM 并将供应商格式统一为 ModelResponse。

    处理三种差异：
      1. 流式 vs 非流式
      2. Anthropic tool args 传 dict，OpenAI 传 JSON 字符串
      3. DeepSeek 思考模式的 reasoning_content 必须在后续请求中传回
    """
    if cfg.stream and hasattr(adapter, "chat_stream"):
        raw = adapter.chat_stream(messages, tools, on_text=_stream_print)
    else:
        raw = adapter.chat(messages, tools)

    # reasoning_content 是 DeepSeek V4 的特殊要求 — 如果 API 返回了但下次请求
    # 不传回，会报 400。所以必须在 ModelResponse 中保留。
    rc = raw.get("reasoning_content") or None

    if raw["role"] == "assistant":
        content = raw.get("content")
        return ModelResponse(
            type="assistant",
            content=content,
            tool_calls=None,
            stop_reason=None,
            reasoning_content=rc,
        )

    tool_calls = []
    for tc in raw.get("tool_calls") or []:
        raw_args = tc["function"]["arguments"]
        if isinstance(raw_args, dict):
            args = raw_args  # Anthropic 原生传 dict
        else:
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {}
        tool_calls.append(
            ToolCall(id=tc["id"], name=tc["function"]["name"], arguments=args)
        )

    return ModelResponse(
        type="tool_calls",
        content=raw.get("content"),
        tool_calls=tool_calls,
        stop_reason="tool_use",
        reasoning_content=rc,
    )


def _stream_print(text: str) -> None:
    """流式输出 — flush=True 确保用户立即看到每个 token"""
    print(text, end="", flush=True)


def _assistant_tool_msg(response: ModelResponse) -> dict[str, Any]:
    """构建一条 assistant 消息，包含所有 tool_calls。

    为什么是单条消息而非多条:
      OpenAI/DeepSeek 的标准格式要求一个 assistant 消息可以包含
      多个 tool_calls。拆成多条消息会导致 API 报错。
    """
    msg: dict[str, Any] = {
        "role": "assistant",
        "content": response.content,
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
            }
            for tc in (response.tool_calls or [])
        ],
    }
    # DeepSeek 思考模式要求 reasoning_content 原样传回
    if response.reasoning_content:
        msg["reasoning_content"] = response.reasoning_content
    return msg


def _tool_result_msg(id: str, name: str, content: str) -> dict[str, Any]:
    """构建 tool 角色消息，tool_call_id 关联到对应的 tool_call"""
    return {
        "role": "tool",
        "tool_call_id": id,
        "content": content,
        "name": name,
    }


def _save_interaction(
    store: MemoryStore, user_input: str, response: str,
) -> None:
    """将一次成功交互写入记忆系统。

    为什么写两条:
      - 第一条带 "interaction" 标签: 完整上下文（用户问啥 + 我答啥）
      - 第二条带 "summary"/"keyword" 标签: 只保留用户请求核心词
      这样无论是语义搜索还是关键词搜索都有概率命中。
    """
    store.add("local", (
        f"Previous user request: {user_input[:150]} | "
        f"Assistant response: {response[:250]}"
    ), tags=["interaction"], source="agent")

    store.add(
        "local",
        f"User first/previous message/request/question/task: {user_input[:100]}",
        tags=["summary", "keyword"],
        source="agent",
    )

    try:
        from .memory.project_memory import ProjectMemory

        workspace = getattr(store, "_workspace", ".")
        ProjectMemory(workspace).capture_from_interaction(user_input, response)
    except Exception:
        pass


def _build_fallback(step: int, error_count: int) -> str:
    return (
        f"Task completed after {step} steps with {error_count} error(s). "
        "The model may not have provided a complete answer."
    )
