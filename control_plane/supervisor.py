"""
监督器 — 记录每一步的 SystemState 和控制指令，支持事后健康报告。

这是控制平面中最简单的组件。它不做任何决策，只是忠实地记录
每一步发生了什么。类比飞机黑匣子 — 不出事不看，出事了它是唯一线索。

为什么需要健康报告？
  在一个长对话中（100+ 步），你很难记得"第 47 步时上下文用了多少"。
  健康报告提供汇总统计：平均错误率、平均上下文使用率、触发压缩次数。
  这些数据可以帮助判断：
    - 是否需要调整 PID 参数
    - 是否需要更多步数
    - 系统是否在某个时刻出现了异常

历史记录是 sliding window 模式（最多 20 条），不保存全量历史。
"""

from __future__ import annotations

from ..core_types import ControlSignal, SystemState


class Supervisor:
    """监督汇总 — 记录每一步的状态和控制指令，可生成健康报告。

    Usage:
        sv = Supervisor()
        sv.record(state, signal)   # 每步调用
        print(sv.report())         # 随时查看健康报告
    """

    def __init__(self, max_history: int = 20):
        self._history: list[tuple[SystemState, ControlSignal]] = []
        self._max_history = max_history

    def record(self, state: SystemState, signal: ControlSignal) -> None:
        """记录一步的状态和发出的控制指令。

        滑动窗口：记录数超过 max_history 时自动丢弃最早的。
        """
        self._history.append((state, signal))
        if len(self._history) > self._max_history:
            self._history.pop(0)  # 丢弃最旧记录

    def report(self) -> str:
        """生成一行健康汇总报告。

        包含：
          - 已记录步数
          - 平均错误率（所有步骤的错误率均值）
          - 平均上下文使用率
          - 触发紧急压缩的次数
        """
        if not self._history:
            return "No data"

        avg_error = sum(s.error_rate for s, _ in self._history) / len(self._history)
        avg_context = sum(s.context_usage for s, _ in self._history) / len(self._history)
        compaction_count = sum(1 for _, sig in self._history if sig.force_compaction)

        return (
            f"Health: steps={len(self._history)}, "
            f"avg_error={avg_error:.1%}, "
            f"avg_context={avg_context:.1%}, "
            f"compactions={compaction_count}"
        )
