"""
反馈控制器 — 基于硬阈值的直接反应

与 PID 的区别：
  PID 是平滑连续的控制器，关心趋势和累积。
  反馈控制器是"触发式"的 — 超过某个阈值就立即执行预设动作。

两条规则：
  1. 错误率 > 30% → 大幅缩减最大步数，强制尽快给出结果
  2. 上下文用量 > 85% → 不管 PID 怎么说，马上压缩
"""

from __future__ import annotations

from ..core_types import ControlSignal, SystemState


class FeedbackController:
    """阈值驱动的反馈控制"""

    def observe(self, state: SystemState) -> ControlSignal:
        signal = ControlSignal()

        # 错误率太高说明模型在错误路径上反复试 —
        # 缩减步数让它尽快收束，避免在错误方向上浪费预算
        if state.error_rate > 0.3:
            signal.adjust_max_steps = 10

        # 上下文接近爆满 — 强制压缩，不等待 PID 平滑判断
        if state.context_usage > 0.85:
            signal.force_compaction = True

        return signal
