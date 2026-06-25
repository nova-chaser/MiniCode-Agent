# ═══════════════════════════════════════════════════════
# main.py — MiniCode-Lite 主入口文件
# 负责: 解析命令行 / 管理对话会话 / 交互式主循环
# ═══════════════════════════════════════════════════════

# __future__ 是 Python 的"未来特性"导入机制，
# annotations 让类型注解变成字符串形式（惰性求值），
# 避免在运行时被评估，从而允许前向引用（forward reference）。
from __future__ import annotations

# ========== 标准库导入 ==========
import sys              # 系统相关，用于修改 Python 搜索路径
from pathlib import Path       # 面向对象的文件路径操作
from typing import Any         # 类型注解支持

# ========== 包路径修正 ==========
# 当脚本直接运行时（如 python main.py），__package__ 是 None，
# 导致相对导入（from .xxx import yyy）失败。
# 下面这段代码将当前文件的父目录加入 sys.path，
# 并手动设置 __package__，使相对导入能正常工作。
if __name__ == "__main__" and not __package__:
    # __file__ 是当前文件的绝对路径
    # .resolve() 解析符号链接，得到真实路径
    # .parent 是父目录（minicode_lite）
    # .parent.parent 是上一级目录（mini_code）
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "minicode_lite"

# ========== 内部模块导入 ==========
from .agent import run_agent, shutdown_mcp, shutdown_team   # Agent 运行与清理
from .config import is_enabled                               # 配置开关检测

# ========== 帮助文本 ==========
# 三引号字符串 """...""" 支持多行文本
# 这里定义了所有可用的斜杠命令及其说明
HELP_TEXT = """Commands:
  /sessions       List saved sessions          # 列出所有已保存的会话
  /resume [id]    Resume a session (latest if no id)  # 恢复指定会话（不传id则恢复最新的）
  /new            Start a new session (save current)  # 开启新会话（自动保存当前会话）
  /save           Save current session         # 手动保存当前会话
  /exit, quit     Exit (auto-saves session)    # 退出程序（自动保存）
  /help           Show this help               # 显示帮助信息"""


def _handle_command(cmd: str, session) -> Any:
    """
    【斜杠命令分发器】
    解析用户输入的斜杠命令（如 /save），执行对应操作。

    参数:
        cmd     : str    — 用户输入的原始命令字符串（如 "/save"）
        session : object — 当前活动的会话对象（可能为 None）

    返回值:
        Any — 如果命令改变了会话，返回新的会话对象；
              否则返回 None（表示会话没有变化）
    """
    # ⏳ 延迟导入（Lazy Import）
    # 只有在真正需要时才导入 session 模块，
    # 可以加快启动速度，避免循环导入问题。
    from .session import (
        create_session,          # 创建新会话
        list_sessions,           # 列出所有会话
        load_latest_session,     # 加载最近一次会话
        load_session,            # 按 ID 加载指定会话
        save_session,            # 保存会话
        format_session_list,     # 将会话列表格式化为可打印文本
        format_session_resume,   # 将会话摘要格式化为可打印文本
    )

    # split(maxsplit=1) 最多分割一次
    # 比如 "/resume abc123" → 分割成 ["/resume", "abc123"]
    parts = cmd.split(maxsplit=1)
    command = parts[0].strip().lower()     # 提取命令部分（小写化）
    arg = parts[1].strip() if len(parts) > 1 else ""  # 提取参数部分（如果有）

    # ---------- 命令匹配分支 ----------
    if command == "/sessions":
        # 获取所有会话列表并打印
        sessions = list_sessions()
        print(format_session_list(sessions))
        return None  # 会话不变

    elif command == "/resume":
        # 如果提供了参数则按 ID 加载，否则加载最近一次会话
        s = load_session(arg) if arg else load_latest_session()
        if s:
            print(format_session_resume(s))  # 打印会话摘要信息
            return s     # 返回加载的会话，替换当前会话
        print("No saved session found.")
        return None

    elif command == "/new":
        # 如果当前有活动会话，先保存它
        if session:
            save_session(session)
            print(f"Session {session.session_id[:8]} saved.")
        # 然后再创建一个全新的会话
        return create_session(str(Path.cwd()))  # 新会话的工作目录为当前目录

    elif command == "/save":
        # 保存当前会话
        if session:
            save_session(session)
            # session_id[:8] 取前8个字符作为简短标识
            print(f"Session {session.session_id[:8]} saved.")
        else:
            print("No active session.")
        return None

    elif command == "/help":
        print(HELP_TEXT)
        return None

    # 如果命令不匹配任何已知命令，返回 None
    return None


def _print_recent_history(messages: list[dict]) -> None:
    """打印最近的对话历史，跳过 system 消息，最多显示最近 6 轮（12 条）。"""
    visible = [m for m in messages if m.get("role") != "system"]
    if not visible:
        return

    recent = visible[-12:]

    print("-" * 40)
    for msg in recent:
        role = msg.get("role", "?")
        content = msg.get("content", "")
        # 提取纯文本（兼容 content 为 list 的情况）
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict):
                    parts.append(str(block.get("text", "")))
            content = "".join(parts)
        if content is None:
            content = ""

        # assistant 消息只有 tool_calls 没有文本时，显示工具调用摘要
        tool_calls = msg.get("tool_calls") or []
        if not str(content).strip() and tool_calls:
            tc_names = [tc.get("function", {}).get("name", "?") for tc in tool_calls]
            content = f"[调用工具: {', '.join(tc_names)}]"

        content = str(content)[:120].replace("\n", " ")

        label = {"user": "You", "assistant": "AI", "tool": "🔧"}.get(role, role)
        print(f"  [{label}] {content}")
    print("-" * 40)
    print()


def main() -> None:
    """
    【主入口函数】
    整个程序的核心交互循环。
    """
    # 打印欢迎信息
    print("MiniCode-Lite  (Ctrl+C to exit)")
    print("-" * 40)

    # 检查会话功能是否启用（通过环境变量 MINICODE_SESSION_ENABLED 控制）
    # is_enabled() 返回布尔值，默认启用（True）
    session_enabled = is_enabled("MINICODE_SESSION_ENABLED", True)
    session = None  # 当前会话，初始为 None

    # ---------- 尝试恢复上次会话 ----------
    if session_enabled:
        from .session import load_latest_session, format_session_resume, create_session

        session = load_latest_session(str(Path.cwd()))
        if session:
            print(f"[Resumed session {session.session_id[:8]}]")
            print(f"  Messages: {len(session.messages)}")
            if session.model:
                print(f"  Model: {session.model}")
            print()

            # 打印最近对话历史（跳过 system 消息，最多显示最近 6 轮）
            _print_recent_history(session.messages)
        else:
            # 没有历史会话 → 立即创建新会话，确保后续消息能持久化
            session = create_session(str(Path.cwd()))

    # ---------- 主交互循环 ----------
    try:
        while True:
            try:
                # input() 在终端显示 "> " 提示符，等待用户输入
                user_input = input("\n> ").strip()
                if not user_input:      # 如果用户只输入了空格或空行
                    continue            # 跳过本次循环

                # ===== 退出命令检测 =====
                if user_input in ("/exit", "quit", "exit"):
                    if session and session_enabled:
                        from .session import save_session
                        save_session(session)  # 退出前保存会话
                        print("Session saved.")
                    break  # 跳出 while 循环

                # ===== 斜杠命令处理 =====
                if user_input.startswith("/"):
                    # _handle_command 要么返回新会话，要么返回 None
                    result = _handle_command(user_input, session)
                    if result is not None:
                        session = result  # 更新当前会话
                    continue  # 命令处理完后回到下一轮输入

                # ===== 普通对话消息 =====
                # 将用户输入发送给 Agent，并获取回复
                response = run_agent(user_input, session=session)
                if response:
                    print(response)  # 打印 Agent 的回复

            # ===== 异常处理 =====
            except KeyboardInterrupt:
                # 用户按下 Ctrl+C
                if session and session_enabled:
                    from .session import save_session
                    save_session(session)
                    print("\nSession saved. Bye.")
                else:
                    print("\nBye.")
                break  # 退出循环

            except EOFError:
                # 用户按下 Ctrl+Z / Ctrl+D（文件结束符）
                if session and session_enabled:
                    from .session import save_session
                    save_session(session)
                    print("\nSession saved. Bye.")
                else:
                    print("\nBye.")
                break  # 退出循环

    finally:
        # ===== 清理资源 =====
        # finally 块确保无论如何都会执行清理操作
        # 即使 try 块中发生了未捕获的异常
        shutdown_team()   # 关闭 Agent 团队（停止子 Agent 进程）
        shutdown_mcp()    # 关闭 MCP（Model Context Protocol）连接


# ========== 程序入口 ==========
# 当且仅当这个文件被直接运行（而不是被 import）时，
# 才执行 main() 函数。
# 这样设计的好处是：如果其他模块 import main.py，
# 不会自动启动交互循环。
if __name__ == "__main__":
    main()
