"""
ControlPlane — 控制平面总调度器

这是所有控制器的胶水层。Agent 主循环每步调用两个方法：
  step_start()  →  进入 LLM 调用前：上下文压缩 + PID 检查
  step_end()    →  LLM 调用后：反馈控制 + PID 调谐 + 自愈 + 监督

调用关系：
  ControlPlane
    ├── ContextCompactor  上下文压缩（预算截断 + 成对裁剪）
    ├── PIDController     内环 PID（每步水位检查）
    ├── OuterPIDTuner     外环 PID 调谐（全局参数自适应）
    ├── FeedbackController 阈值反馈（错误率/上下文超限的直接反应）
    ├── SelfHealingEngine  故障自愈（四类故障的诊断与修复）
    └── Supervisor         健康监控（历史记录 + 报告）
"""

from __future__ import annotations

from typing import Any

from ..compact import ContextCompactor
from ..compact.strategies import estimate_usage
from ..core_types import SystemState
from ..healing import SelfHealingEngine
from ..intelligence import ClassifiedError
from .feedback import FeedbackController
from .pid import PIDController
from .pid_tuner import OuterPIDTuner
from .supervisor import Supervisor


class ControlPlane:
    """统一编排所有控制器的中央调度器"""

    def __init__(self):
        self.pid = PIDController()
        self.pid_tuner = OuterPIDTuner()
        self.feedback = FeedbackController()
        self.supervisor = Supervisor()
        self.compactor = ContextCompactor()
        self.healer = SelfHealingEngine(compactor=self.compactor)
        self._error_history: list[int] = []  # 最近 5 步的每步错误数

    def step_start(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """LLM 调用前：预算压缩 → PID 水位检查 → 必要时强制压缩"""
        # 先把过长的工具结果截断（>4096 字符的不会完整有用）
        messages = self.compactor.process_request(messages, force_compact=False)

        # PID 检查：当前水位是否触发压缩
        usage = estimate_usage(messages)
        if self.pid.should_compact(usage):
            # 成对裁剪：以"工具调用→工具结果"为单位丢掉最旧的
            messages = self.compactor.process_request(messages, force_compact=True)

        return messages

    def step_end(
        self,
        step: int,
        error_count: int,
        max_steps: int,
        messages: list[dict[str, Any]],
        classified_errors: list[ClassifiedError] | None = None,
    ) -> int:
        """LLM 调用后：收集状态 → 反馈 → 调谐 → 自愈 → 监督记录。

        返回可能被修改过的 max_steps（被反馈或自愈缩减）。
        """
        context_usage = estimate_usage(messages)
        error_rate = error_count / max(step, 1)

        # 计算振荡指数 — 最近 5 步错误数的变异系数（标准差/均值）
        # 高振荡意味着系统状态不稳定，在"正常"和"大量报错"间来回跳
        self._error_history.append(error_count)
        if len(self._error_history) > 5:
            self._error_history.pop(0)
        oscillation_index = self._calc_oscillation()

        state = SystemState(
            error_rate=error_rate,
            context_usage=context_usage,
            step_count=step,
            oscillation_index=oscillation_index,
        )

        # 步骤 1：外环根据全局状态调整内环 PID 参数
        kp, ki, kd = self.pid_tuner.update(error_rate, oscillation_index)
        self.pid.tune(kp, ki, kd)

        # 步骤 2：反馈控制器根据阈值产生直接指令
        signal = self.feedback.observe(state)
        if signal.adjust_max_steps is not None:
            max_steps = min(max_steps, signal.adjust_max_steps)
        if signal.force_compaction:
            messages = self.compactor.process_request(messages, force_compact=True)

        # 步骤 3：自愈引擎诊断故障模式并执行修复动作
        healing_actions = self.healer.check_and_heal(state, classified_errors)
        max_steps, messages = self.healer.apply(
            healing_actions, state, max_steps,
            pid_tuner=self.pid_tuner, messages=messages,
        )

        # 步骤 4：监督器记录本步状态，支持事后查健康报告
        self.supervisor.record(state, signal)

        return max_steps

    def handle_api_error(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """API 调用直接失败时（如 500 错误），紧急裁剪后重试"""
        return self.compactor.reactive_recover(messages)

    def _calc_oscillation(self) -> float:
        """计算最近 5 步的振荡指数（变异系数）。

        变异系数 = 标准差 / 均值。高值意味着错误数剧烈波动。
        """
        if len(self._error_history) < 2:
            return 0.0
        n = len(self._error_history)
        mean = sum(self._error_history) / n
        if mean == 0:
            return 0.0
        variance = sum((x - mean) ** 2 for x in self._error_history) / n
        return (variance ** 0.5) / mean
