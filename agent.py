"""
MiniCode-Lite Agent 主循环

整体架构：
  main.py (CLI) → run_agent() → [Think ⇄ Act ⇄ Observe] → 返回结果

一次 run_agent() 调用 = 一次完整的"用户输入 → 最终回复"。
内部采用 ReAct (Reasoning + Acting) 三段式循环：
  Think    — 模型输出推理文本，解释当前需要做什么、为什么
  Act      — 基于推理发出工具调用（读文件、写文件、跑命令...）
  Observe  — 执行工具，将格式化结果反馈给下一轮 Think

可通过 MINICODE_REACT_ENABLED=0 环境变量回退到旧式单段循环。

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
from .core_types import ModelResponse, ReactStep, ToolCall, ToolResult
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

    # ── ReAct 模式开关 ──
    # MINICODE_REACT_ENABLED=0 可回退到旧行为，不改动消息格式
    react_enabled = is_enabled("MINICODE_REACT_ENABLED", True)
    react_trace: list[ReactStep] = []

    # ════════════════════════════════════════════════════════════════════════
    #  Agent 主循环 — ReAct 三段式：Think → Act → Observe
    #
    #  每轮迭代：
    #    THINK    — LLM 输出推理文本（为什么这样做 / 还需要什么信息）
    #    ACT      — 基于推理发出工具调用（或输出最终回答）
    #    OBSERVE  — 执行工具，将结果格式化反馈给下一轮 THINK
    #
    #  feature flag: MINICODE_REACT_ENABLED=0 回退到旧式单段循环
    # ════════════════════════════════════════════════════════════════════════
    while step < cfg.max_steps:
        step += 1

        # 进入步前检查：预算压缩 + PID 上下文水位检查
        messages = orch.step_start(messages)

        # ─── THINK ──────────────────────────────────────────────────
        # 调用 LLM：如果是 ReAct 模式，模型应输出 Thought: 文本
        # （可能附带 tool_calls，也可能只是纯思考文本）
        # ReAct + 流式：用 _make_react_stream_callback 实现打字机思考展示
        try:
            stream_cb = _make_react_stream_callback() if (react_enabled and cfg.stream) else None
            response = _safe_call_llm(adapter, messages, tools_schema, cfg, on_text=stream_cb)
        except ConnectionError as e:
            msg = f"Network error: {e}"
            _save_interaction(store, user_input, msg)
            return _exit(msg)
        except Exception as e:
            msg = f"API error: {e}"
            _save_interaction(store, user_input, msg)
            return _exit(msg)

        # 提取推理文本（DeepSeek reasoning_content 或 content 字段中的 Thought:）
        thinking = _extract_thinking(response) if react_enabled else ""

        # ─── 分支 A：模型返回最终文本（纯回答，无工具调用）───
        if response.type == "assistant":
            if response.content and response.content.strip():
                messages.append({"role": "assistant", "content": response.content})
                cfg.max_steps = orch.step_end(
                    step, error_count, cfg.max_steps, messages,
                    classified_errors=classified_errors,
                )
                _save_interaction(store, user_input, response.content)
                if cfg.stream:
                    print()
                    return _exit("")
                return _exit(response.content)

            # 空内容 → nudge 重试
            empty_retries += 1
            if empty_retries <= 2:
                if classified_errors:
                    last = classified_errors[-1]
                    nudge = NudgeGenerator.generate(last, error_count)
                else:
                    nudge = (
                        "Continue with the ReAct format: "
                        "Thought: <your reasoning> followed by Action: <tool call or final answer>. "
                        "Based on the observations above, what is your next step?"
                    )
                messages.append({"role": "user", "content": nudge})
                continue

            msg = _build_fallback(step, error_count)
            _save_interaction(store, user_input, msg)
            return _exit(msg)

        # ─── 分支 B：模型发出工具调用 ───
        if response.type == "tool_calls" and response.tool_calls:
            empty_retries = 0

            # ── ReAct 模式：展示 Thinking ──
            if react_enabled:
                if cfg.stream and thinking:
                    # 思考已通过流式回调逐字展示，关闭思考框
                    print("\n  ╰" + "─" * 54)
                elif thinking:
                    # 非流式：一次性展示完整思考
                    _display_thinking(step, thinking)
                _format_action_display(response.tool_calls)

            # ── ACT：调度执行（权限审查 → 并发/串行分流 → 执行）──
            scheduler = ToolScheduler(registry, permission_reviewer=reviewer)
            results = scheduler.execute_all(response.tool_calls)

            # ── OBSERVE：格式化结果并反馈 ──
            messages.append(_assistant_tool_msg(response))

            observations: list[str] = []
            step_errors = 0

            for tc, result in zip(response.tool_calls, results):
                if not result.success:
                    error_count += 1
                    step_errors += 1
                    classified = ErrorClassifier.classify(result.output, tc.name)
                    classified_errors.append(classified)
                obs_content = _tool_result_msg(tc.id, tc.name, result.output)["content"]
                observations.append(obs_content)
                messages.append(_tool_result_msg(tc.id, tc.name, result.output))

                # ReAct 模式：展示每条观察结果
                if react_enabled:
                    display = _format_observation_display(
                        tc.name, result.success, result.output
                    )
                    print(display)

            # ── ReAct 模式：记录本步到追踪链 ──
            if react_enabled:
                react_trace.append(ReactStep(
                    step=step,
                    thinking=thinking,
                    tool_calls=response.tool_calls,
                    observations=observations,
                    error_count=step_errors,
                ))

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

            # ReAct 模式：步骤间打印分隔，清晰区分每轮 Think-Act-Observe
            if react_enabled:
                print()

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
        "Follow this ReAct (Reasoning + Acting) process for each step:\n"
        "\n"
        "1. Thought: Before taking any action, explain your reasoning — "
        "what you know, what you need to find out, and why you're choosing "
        "this approach.\n"
        "2. Action: Based on your reasoning, either use a tool OR provide "
        "your final answer.\n"
        "3. Observation: The tool result will be provided. Use it to inform "
        "your next thought.\n"
        "\n"
        "Always structure your response as:\n"
        "Thought: <your step-by-step reasoning>\n"
        "Action: <tool call or final answer>\n"
        "\n"
        "When the task is complete, provide your final answer after Thought: "
        "without calling any tools."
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
    on_text: Any = None,
) -> ModelResponse:
    """调用 LLM 并将供应商格式统一为 ModelResponse。

    处理三种差异：
      1. 流式 vs 非流式
      2. Anthropic tool args 传 dict，OpenAI 传 JSON 字符串
      3. DeepSeek 思考模式的 reasoning_content 必须在后续请求中传回

    on_text: 流式文本回调，默认 _stream_print。
              ReAct 模式下传入 _make_react_stream_callback() 的返回值，
              以展示带格式的实时思考过程。
    """
    if cfg.stream and hasattr(adapter, "chat_stream"):
        raw = adapter.chat_stream(messages, tools, on_text=on_text or _stream_print)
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


# ════════════════════════════════════════════════════════════════════════════
# ReAct 辅助函数 — Think / Act / Observe 三段式循环
# ════════════════════════════════════════════════════════════════════════════

def _extract_thinking(response: ModelResponse) -> str:
    """从模型响应中提取纯推理文本（不含工具调用内容）。

    推理来源优先级：
      1. DeepSeek reasoning_content — 最纯的思考链
      2. 响应的 content 字段 — 模型明确输出的 Thought: 文本
      3. 空字符串 — 模型没输出显式思考

    Claude Code 做法：思考和行动是同一个响应中的独立 block。
    MiniCode 适配：不同模型实现方式不同，统一用此函数提取。
    """
    if response.reasoning_content:
        return response.reasoning_content.strip()
    if response.content:
        content = response.content.strip()
        if content:
            return content
    return ""


def _display_thinking(step: int, thinking: str, max_len: int = 600) -> None:
    """在 CLI 中展示当前步骤的推理内容。

    过长时截断，避免刷屏。用户可以通过 session 回放看到完整推理链。
    """
    if not thinking:
        return
    display = thinking if len(thinking) <= max_len else thinking[:max_len] + "..."
    # 用缩进和视觉分隔符区分思考和其他输出
    print(f"\n  ┌─ Thought ({step}) ──────────────────────────────")
    for line in display.split("\n")[:20]:
        print(f"  │ {line}")
    print(f"  └────────────────────────────────────────────────")


def _format_action_display(tool_calls: list[ToolCall]) -> None:
    """展示即将执行的动作（工具调用摘要）。"""
    for tc in tool_calls:
        name = tc.name
        args_summary = ", ".join(
            f"{k}={repr(v)[:60]}" for k, v in tc.arguments.items()
        )
        print(f"  → {name}({args_summary})")


def _format_observation_display(name: str, success: bool, output: str) -> str:
    """格式化单个观察结果用于展示。成功/失败用不同前缀标记。"""
    prefix = "✓" if success else "✗"
    preview = output[:200].replace("\n", "\\n")
    if len(output) > 200:
        preview += "..."
    return f"  {prefix} {name}: {preview}"


def _make_react_stream_callback():
    """创建一个 ReAct 感知的流式文本回调。

    行为模拟 Claude Code 的 Thinking 区块：
      - 首个 token 到达时打印思考框头部
      - 后续 token 追加打印（打字机效果）
      - 每步调用此函数获得全新闭包，保证每次思考独立

    用法：
      cb = _make_react_stream_callback()
      adapter.chat_stream(messages, tools, on_text=cb)
    """
    state = {"started": False, "line_len": 0}

    def on_text(text: str) -> None:
        if not state["started"]:
            print(f"\n  ╭─ Thinking ─".ljust(55, "─"))
            print("  │ ", end="", flush=True)
            state["started"] = True
            state["line_len"] = 4
        # 逐字输出，遇到换行时保持缩进对齐
        for ch in text:
            print(ch, end="", flush=True)
            state["line_len"] += 1
            if ch == "\n":
                print("  │ ", end="", flush=True)
                state["line_len"] = 4

    return on_text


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
    """构建 tool 角色消息，用 Observation 标签包裹以维持 ReAct 循环。

    Observation 标签帮助模型识别"这是上一步的结果，现在应该基于它继续推理"，
    而不是把工具结果当成一段随意的文本。
    """
    return {
        "role": "tool",
        "tool_call_id": id,
        "content": f"[Observation from {name}]\n{content}",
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
