"""
自愈引擎 — 检测故障模式并自动执行修复动作。

与 PID 和 Feedback（调节系统参数）不同，自愈引擎做的是"修复动作"：
  - PID：调 KP/KI/KD → "我给你更多空间，你自己想办法"
  - Feedback：缩减步数/强制压缩 → "停下，立刻处理"
  - SelfHealing：注入提示/恢复上下文 → "你遇到了 3 次同一个错误，换个思路"

四种故障模式：

  1. ERROR_SPIKE（错误尖峰）
     条件：error_rate > 30%
     动作：max_steps 缩减到 10 → 强制尽早结束，减少糟糕方向上的浪费

  2. OSCILLATION（振荡）
     条件：oscillation_index > 0.6（系统在好坏之间剧烈波动）
     动作：PID KI 减半 → 降低积分项的累积效应，减少过冲

  3. REPEATED_SAME_ERROR（同类错误重复）
     条件：最近 3 条错误都是同一类别
     动作：注入一条 system hint 消息 → "同一个错误出现了多次，换种方式试试"

  4. CONTEXT_OVERFLOW（上下文溢出）
     条件：context_usage > 90%
     动作：应急压缩 → 只保留 system + 最近 1 轮 + 当前 user 消息

错误历史管理：
  最多保留最近 20 条 ClassifiedError——太老的跟当前问题无关。
  用 sliding window 而非全量记录，防止无限增长。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from ..compact import ContextCompactor
from ..core_types import SystemState
from ..intelligence import ClassifiedError


class FaultType(Enum):
    """四种可检测的故障模式"""
    ERROR_SPIKE = "error_spike"              # 错误率突然飙升
    OSCILLATION = "oscillation"              # 系统状态在好坏间振荡
    REPEATED_SAME_ERROR = "repeated_same_error"  # 同类错误反复出现
    CONTEXT_OVERFLOW = "context_overflow"    # 上下文即将爆满


class HealingStatus(Enum):
    """治愈动作的执行状态"""
    PENDING = "pending"   # 待执行（check_and_heal 产出）
    APPLIED = "applied"   # 已执行（apply 调用后）
    SKIPPED = "skipped"   # 跳过（如 PID 调谐器未传入）


@dataclass
class HealingAction:
    """单条自愈动作"""
    action_id: str             # 动作标识，如 "reduce_max_steps"
    fault_type: FaultType      # 触发此动作的故障类型
    description: str           # 人类可读的描述文本
    status: HealingStatus = HealingStatus.PENDING


class SelfHealingEngine:
    """自愈引擎 — 检测故障 → 生成动作 → 执行动作。

    使用方式：
      actions = healer.check_and_heal(state, classified_errors)
      max_steps, messages = healer.apply(actions, state, max_steps,
                                          pid_tuner=pid_tuner, messages=messages)
    """

    def __init__(self, compactor: ContextCompactor | None = None):
        self.compactor = compactor
        self._error_history: list[ClassifiedError] = []  # 最近 20 条错误记录

    def check_and_heal(
        self,
        state: SystemState,
        classified_errors: list[ClassifiedError] | None = None,
    ) -> list[HealingAction]:
        """诊断当前系统状态，返回需要执行的自愈动作列表。

        这是"检测"阶段：只看不动手。返回的动作在 apply() 中执行。
        """
        actions: list[HealingAction] = []

        # 更新错误历史（sliding window，最多 20 条）
        if classified_errors:
            self._error_history.extend(classified_errors)
            if len(self._error_history) > 20:
                self._error_history = self._error_history[-20:]

        # ── 检测 1：错误尖峰 ──
        # 30%+ 的错误率说明模型在错误方向上一路狂奔
        # → 强行缩减步数，让它尽快收束
        if state.error_rate > 0.3:
            actions.append(HealingAction(
                action_id="reduce_max_steps",
                fault_type=FaultType.ERROR_SPIKE,
                description=f"Error rate {state.error_rate:.2f} > 0.3, reducing max steps",
            ))

        # ── 检测 2：持续振荡 ──
        # 振荡指数 > 0.6 说明系统在"正常"和"大量报错"间反复跳
        # → 降低 KI 让 PID 系统不那么"过激反应"
        if state.oscillation_index > 0.6:
            actions.append(HealingAction(
                action_id="tune_pid",
                fault_type=FaultType.OSCILLATION,
                description=f"Oscillation {state.oscillation_index:.2f} > 0.6, reducing PID gain",
            ))

        # ── 检测 3：同类错误连续出现 3 次 ──
        # 条件：最近 3 条分类结果全是同一类错误 + 置信度 > 0.3
        # → 注入提示消息，告诉 Agent "这条路走不通，换个法子"
        if len(self._error_history) >= 3:
            recent = self._error_history[-3:]
            cats = {e.category for e in recent}
            if len(cats) == 1 and recent[-1].confidence > 0.3:
                actions.append(HealingAction(
                    action_id="inject_context_hint",
                    fault_type=FaultType.REPEATED_SAME_ERROR,
                    description=f"Repeated {recent[-1].category.value} error 3+ times, injecting hint",
                ))

        # ── 检测 4：上下文接近爆满 ──
        # usage > 90% → LLM 马上就没有空间生成新 token 了
        # → 紧急压缩，不等 PID 慢悠悠地判断
        if state.context_usage > 0.90:
            actions.append(HealingAction(
                action_id="reactive_compact",
                fault_type=FaultType.CONTEXT_OVERFLOW,
                description=f"Context usage {state.context_usage:.2f} > 0.90, reactive compact",
            ))

        return actions

    def apply(
        self,
        actions: list[HealingAction],
        state: SystemState,
        max_steps: int,
        pid_tuner: Any = None,
        messages: list[dict[str, Any]] | None = None,
    ) -> tuple[int, list[dict[str, Any]]]:
        """执行所有待处理的治愈动作。返回 (修正后的 max_steps, 修正后的 messages)。

        每个动作的具体行为：
          reduce_max_steps    → max_steps = min(max_steps, 10)
          tune_pid            → 外环 KI 减半，降低积分累积
          inject_context_hint  → 在 system 消息后插入一条提示
          reactive_compact    → 应急压缩（只保留最近 1 轮）
        """
        for action in actions:
            if action.status != HealingStatus.PENDING:
                continue  # 已经执行过的跳过

            if action.action_id == "reduce_max_steps":
                # 把最大步数限制到 10，强制 Agent 尽快给出结果
                max_steps = min(max_steps, 10)
                action.status = HealingStatus.APPLIED

            elif action.action_id == "tune_pid" and pid_tuner:
                # KI 减半：降低积分项的累积效应，减少压缩/解压的过冲
                pid_tuner.ki = max(0.02, pid_tuner.ki * 0.5)
                action.status = HealingStatus.APPLIED

            elif action.action_id == "inject_context_hint" and messages:
                # 在 system 消息后面插入一条提示
                # 不替换 system、不放在末尾——放在 sys 之后让它自然进入 LLM 的注意力
                hint = {
                    "role": "system",
                    "content": (
                        "Note: The same type of error has occurred repeatedly. "
                        "Double-check your approach before retrying."
                    ),
                }
                insert_at = 1 if messages and messages[0].get("role") == "system" else 0
                messages.insert(insert_at, hint)
                action.status = HealingStatus.APPLIED

            elif action.action_id == "reactive_compact" and self.compactor and messages:
                # 调用 Compactor 的应急压缩（只保留最近 1 轮）
                messages = self.compactor.reactive_recover(messages)
                action.status = HealingStatus.APPLIED

        return max_steps, messages or []
