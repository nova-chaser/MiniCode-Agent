"""
上下文压缩器 — 统一编排多种压缩策略，由 ControlPlane 调用。

这是三种压缩策略的统一入口。它不实现具体逻辑，
而是按顺序调用 ToolResultBudgetManager → PairAwareTruncator。
ControlPlane 只跟 Compactor 打交道，不用管内部有几种策略。
"""

from __future__ import annotations

from typing import Any

from .strategies import (
    ToolResultBudgetManager,
    PairAwareTruncator,
    estimate_usage,
    CONTEXT_WINDOW,
)

# 目标水位：当上下文使用率超过 70% 时触发成对截断
# 留 30% 空间给 LLM 新生成的 token（回复 + 新一轮 tool_calls）
_TARGET_USAGE = 0.70


class ContextCompactor:
    """上下文压缩器 — 统一编排压缩策略。

    两种调用方式：
      1. process_request()  — LLM 调用前主动压缩（每步都调用）
      2. reactive_recover() — API 报错后紧急压缩（重试前调用）
    """

    def __init__(self):
        self.budget = ToolResultBudgetManager()
        self.truncator = PairAwareTruncator()

    def process_request(
        self,
        messages: list[dict[str, Any]],
        force_compact: bool = False,
    ) -> list[dict[str, Any]]:
        """LLM 调用前的常规压缩。

        两步走：
          1. Budget 压缩：把过长的工具结果截断（轻量、安全）
          2. 水位检查：如果使用率 > 70% 或被强制压缩 → 成对裁剪

        force_compact=True 来自 PID 的 should_compact() 信号，
        表示"当前水位需要压缩，不管实际使用率是多少"。
        """
        # 步骤 1：截断过长的工具结果
        messages, _ = self.budget.compress(messages)

        # 步骤 2：检查水位，超 70% 则成对丢弃旧轮次
        usage = estimate_usage(messages)
        if usage > _TARGET_USAGE or force_compact:
            # keep_ratio 动态计算：水位越高越激进地丢弃
            # 70% → keep_ratio ≈ 0.12（保留 12%）
            # 100% → keep_ratio ≈ 0.15（最低保留 15%，极端情况）
            pressure = min(1.0, usage)
            keep_ratio = max(0.15, 0.40 - pressure * 0.4)
            messages = self.truncator.truncate(messages, keep_ratio=keep_ratio)

        return messages

    def reactive_recover(
        self,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """API 拒绝了请求（413 Payload Too Large 或 400 Bad Request）→ 紧急压缩。

        直接调用 PairAwareTruncator.reactive_truncate()，
        只保留 system + 最近 1 轮 + 当前 user 消息。
        """
        return self.truncator.reactive_truncate(messages)
