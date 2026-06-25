"""
上下文压缩策略 — 在 LMM 调用前裁剪超长内容。

MiniCode 面临一个核心矛盾：
  LLM 的上下文窗口是有限的（128K token），但对话越长消息就越多。
  上下文管理器负责在"保留历史"和"腾出空间"之间做权衡。

三种压缩策略：

  1. ToolResultBudgetManager（工具结果截断）
     - 原理：工具结果超过 4096 字符的部分通常没有完整价值
     - 动作：把过长的内容截断，尾部加 "[truncated, saved ~X bytes]"
     - 时机：每次 LLM 调用前自动执行，不破坏消息结构

  2. PairAwareTruncator（成对感知截断）
     - 原理：消息以"工具调用→工具结果"为单元成对出现
     - 如果直接按消息数截断，可能切到一对中间 → 破环消息结构
     - 做法：先识别所有完整配对（round），再丢弃最旧的 N 个配对
     - 时机：上下文超过 70% 时触发

  3. Reactive Truncate（应急压缩）
     - 原理：API 返回 400/413（请求过大）时，必须立刻大幅压缩
     - 动作：只保留 system + 最近 1 轮 + 最后一条 user 消息
     - 时机：API 调用直接失败后，重试前

Token 估算的简化方案：
  不用 tiktoken（多一个依赖），用启发式估算：
    英文 ~4 字符/token，中文 ~2 字符/token
  误差在 10-15% 范围内，对压缩决策来说足够精确。
"""

from __future__ import annotations

from typing import Any

# ── Token 估算（唯一定义，整个模块共用）───────────────────────────────────

# DeepSeek V4 / GPT-4 的上下文窗口大小
CONTEXT_WINDOW = 128_000


def estimate_tokens(text: str) -> int:
    """粗略估算 token 数，用于上下文使用率计算。

    不追求精确（不需要 tiktoken），只要能判断"用了大概 60% 还是 90%"就够用。

    英文编码（拉丁字符）：每个 token 约 4 个字符（"Hello world" = 11 字符 ≈ 3 token）
    中文编码（CJK 字符）：每个 token 约 2 个字符（"你好世界" = 4 字符 ≈ 2 token）
    """
    if not text:
        return 0
    # 统计 CJK 字符数（Unicode 范围 U+4E00 ~ U+9FFF）
    cjk = sum(1 for c in text if "一" <= c <= "鿿")
    return len(text) // 4 + cjk // 2


def estimate_usage(messages: list[dict[str, Any]]) -> float:
    """估算消息列表占上下文窗口的比例 (0.0 ~ 1.0)。

    遍历所有消息的 content 和 tool_calls 中的 arguments，
    累加 token 数，除以 128K 得到比例。
    """
    total = 0
    for m in messages:
        content = m.get("content") or ""
        # 多模态 content (list of blocks)
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    total += estimate_tokens(block.get("text", ""))
                elif isinstance(block, dict) and block.get("type") == "tool_result":
                    c = block.get("content", "")
                    total += estimate_tokens(c if isinstance(c, str) else str(c))
        else:
            total += estimate_tokens(str(content))
        # 工具调用的参数也是 token（JSON 字符串）
        for tc in m.get("tool_calls") or []:
            if isinstance(tc, dict):
                total += estimate_tokens(tc.get("function", {}).get("arguments", ""))
    return total / CONTEXT_WINDOW


# ── 工具结果预算管理 ─────────────────────────────────────────────────────

_TOOL_SUMMARY_LIMIT = 4096  # 超过此大小的 tool result 被压缩


class ToolResultBudgetManager:
    """超大工具结果压缩 — 保留前 4096 字符，其余丢弃标记。

    为什么要截断工具结果？
      一个 read_file 可能返回 50K 字符的源代码。
      如果不截断，3-4 次文件读取就占满上下文窗口。
      但保留前 4096 字符通常足够理解文件的前半部分结构。
      如果需要看后面，Agent 会用 offset/limit 参数重新读。
    """

    @staticmethod
    def compress(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        """压缩所有 role=tool 的消息。返回 (新消息列表, 节省的 token 数)。"""
        saved = 0
        compressed = []
        for m in messages:
            if m.get("role") == "tool":
                content = m.get("content", "") or ""
                if isinstance(content, str) and len(content) > _TOOL_SUMMARY_LIMIT:
                    remaining = len(content) - _TOOL_SUMMARY_LIMIT
                    saved_tok = remaining // 4  # 粗略估算节省的 token
                    saved += saved_tok if saved_tok > 0 else 0
                    # 保留前 4096 字符，尾部加截断提示
                    m = dict(m, content=content[:_TOOL_SUMMARY_LIMIT] + f"\n... [truncated, saved ~{remaining} bytes]")
            compressed.append(m)
        return compressed, saved


# ── 完整的"轮次"识别 ─────────────────────────────────────────────────────

def _find_rounds(
    messages: list[dict[str, Any]],
) -> list[tuple[int, int]]:
    """识别所有完整的 (assistant_tool_calls → tool_results) 配对。

    一轮对话的标准模式：
      assistant: {role: "assistant", tool_calls: [{id: "call_1"}, {id: "call_2"}]}
      tool:      {role: "tool", tool_call_id: "call_1", content: "..."}
      tool:      {role: "tool", tool_call_id: "call_2", content: "..."}

    返回 [(start_index, end_index), ...]，每对包含起点（assistant 消息）和终点（最后一条 tool 消息）。

    为什么需要这个？
      上下文压缩必须以"轮"为单位丢弃，不能切到一对中间。
      如果只丢 assistant 不丢 tool → tool 消息失去来源，LLM 会困惑。
      如果只丢 tool 不丢 assistant → assistant 的 tool_calls 成了孤儿。
    """
    rounds: list[tuple[int, int]] = []
    i = 0
    while i < len(messages):
        m = messages[i]
        # 找到 assistant 发出的 tool_calls
        if m.get("role") == "assistant" and m.get("tool_calls"):
            # 收集这个 assistant 消息中的所有 tool_call id
            call_ids = {tc["id"] for tc in m["tool_calls"] if isinstance(tc, dict) and tc.get("id")}
            round_start = i
            i += 1

            # 继续扫描后续的 tool 消息，直到所有 tool_call 都有对应的结果
            resolved_ids: set[str] = set()
            while i < len(messages) and messages[i].get("role") == "tool":
                tcid = messages[i].get("tool_call_id", "")
                if tcid in call_ids:
                    resolved_ids.add(tcid)
                if resolved_ids == call_ids:
                    # 完美！所有 tool_call 都找到了对应的结果 → 这是一个完整轮次
                    rounds.append((round_start, i))
                    i += 1
                    break
                i += 1
            # 如果 while 正常结束（没有 break）→ 有 tool_call 没找到对应结果 → 不完整，不算
        else:
            i += 1
    return rounds


class PairAwareTruncator:
    """以"对话轮次"为单位裁剪消息历史。

    与"截断到前 N 条消息"的区别：
      普通截断：keep messages[:N] → 可能切断 assistant/tool 配对
      成对截断：keep last K rounds → 每轮都是完整的 assistant+tool 组合
    """

    @staticmethod
    def truncate(
        messages: list[dict[str, Any]],
        keep_ratio: float = 0.33,
    ) -> list[dict[str, Any]]:
        """保留最近 keep_ratio 比例的轮次，丢弃最早的。

        例如 10 轮对话、keep_ratio=0.33 → 保留最近 3 轮，丢弃前 7 轮。

        特殊处理：
          - ≤2 条消息 → 不丢弃任何东西
          - 保留部分永远 ≥1 轮
          - system 消息始终保留（它定义了 Agent 的行为规则）
        """
        if len(messages) <= 2:
            return messages

        rounds = _find_rounds(messages)

        droppable_rounds = list(rounds)  # 浅拷贝
        keep_count = max(1, int(len(rounds) * keep_ratio))

        if len(droppable_rounds) > keep_count:
            to_drop = len(droppable_rounds) - keep_count
            # 截断点：在倒数第 to_drop 轮的最后一条消息之后
            cut_point = droppable_rounds[to_drop - 1][1] + 1
        else:
            return messages  # 轮次不够多，无需丢弃

        # system 消息始终保留（它定义了 Agent 的核心行为）
        system_msgs = [m for m in messages[:cut_point] if m.get("role") == "system"]
        kept = messages[cut_point:]  # 截断点之后的所有消息

        # 只保留最早的 system 消息（多个 system 可能来自自愈注入等）
        result = list(system_msgs[:1]) if system_msgs else []
        result.extend(kept)

        return result

    @staticmethod
    def reactive_truncate(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """应急压缩：API 已拒绝请求（413/400），必须大幅裁剪才能重试成功。

        策略极其激进：
          1. 保留 system 消息（最多 1 条）
          2. 保留最近的 1 轮完整对话
          3. 保留最后一条 user 消息（当前问题）
          4. 丢弃其余所有

        这是最后的防线 — 宁可丢历史，不能让对话失败。
        """
        rounds = _find_rounds(messages)
        system_msgs = [m for m in messages if m.get("role") == "system"]

        result = system_msgs[:1] if system_msgs else []

        # 保留最近一轮（如果有完整轮次）
        if rounds:
            last_round = rounds[-1]
            result.extend(messages[last_round[0] : last_round[1] + 1])

        # 确保最后一条是 user 消息（当前的提问）
        for m in reversed(messages):
            if m.get("role") == "user" and m not in result:
                result.append(m)
                break

        return result
