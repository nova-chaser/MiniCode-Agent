"""
内环 PID 控制器 — 控制上下文使用的"水位"。

类比：
  你有个水桶（LLM 上下文窗口），水位（令牌使用量）在不断变化。
  PID 的作用是：当水位超过 70% 时，触发压缩（丢掉旧消息），
  让水位回到安全线以下。太低不压缩（保留更多历史），太高果断压缩。

为什么用 PID 而非简单阈值：
  简单阈值"超 85% 就压"会导致抖动 — 压缩后水位降了，新消息进来马上又超。
  PID 用比例(P)+积分(I)+微分(D)三项平滑输出，既能快速响应突发增长，
  又能避免阈值附近的频繁开关。

抗饱和积分 (anti-windup)：
  如果连续多步超过设定点，积分项会无限累积，导致压缩输出过大、
  回落后持续过度压缩。钳位到 [-0.5, 0.5] 防止这种情况。
"""

from __future__ import annotations

from ..compact.strategies import estimate_usage


class PIDController:
    """内环 PID — 设定点 70%，输出 > 0.15 触发压缩"""

    def __init__(
        self,
        setpoint: float = 0.70,
        kp: float = 2.0,
        ki: float = 0.15,
        kd: float = 0.3,
    ):
        self.setpoint = setpoint  # 目标水位（上下文窗口的 70%）
        self.kp = kp              # 比例系数 — 对当前偏差的响应强度
        self.ki = ki              # 积分系数 — 对历史累积偏差的响应强度
        self.kd = kd              # 微分系数 — 对偏差变化趋势的响应强度
        self.integral = 0.0
        self.prev_error = 0.0

    def compute(self, usage: float) -> float:
        """计算 PID 输出值。正值表示需压缩，负值表示正常。"""
        error = usage - self.setpoint  # 当前偏差（正=超了，负=还远）
        self.integral += error
        # 积分钳位：防止长时间超设定点后积分项变得过大
        self.integral = max(-0.5, min(0.5, self.integral))
        derivative = error - self.prev_error  # 偏差变化率（趋势）
        self.prev_error = error
        return self.kp * error + self.ki * self.integral + self.kd * derivative

    def should_compact(self, usage: float) -> bool:
        """PID 输出超过压缩阈值时触发上下文压缩"""
        return self.compute(usage) > 0.15

    def tune(self, kp: float, ki: float, kd: float) -> None:
        """外环调谐器动态修改增益参数"""
        self.kp = kp
        self.ki = ki
        self.kd = kd

    def reset(self) -> None:
        """重置积分和历史误差（对话结束或手动重置时调用）"""
        self.integral = 0.0
        self.prev_error = 0.0
