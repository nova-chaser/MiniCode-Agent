"""
外环 PID 调谐器 — 根据系统全局状态实时调整内环 PID 的参数。

两个环的分工：
  - 内环（PIDController）：每步检查"当前上下文水位"，决定压不压缩
  - 外环（OuterPIDTuner）：每隔几步检查"整体健康状况"，调整内环参数

调谐逻辑（三条规则）：
  1. 振荡加剧（来回压缩/解压）→ 降低 KI 减少过激反应，提高 KD 增加阻尼
  2. 错误率飙升 → 提高 KP 让系统更激进地压缩，腾出空间给模型思考
  3. 进入稳态（低错误 + 无振荡）→ 重置所有参数到默认值
"""

from __future__ import annotations


class OuterPIDTuner:
    """外环 PID 参数自适应调谐器"""

    def __init__(self):
        self.kp = 2.0
        self.ki = 0.15
        self.kd = 0.3
        self._kp_default = 2.0
        self._ki_default = 0.15
        self._kd_default = 0.3

    def update(
        self, error_rate: float, oscillation: float
    ) -> tuple[float, float, float]:
        """根据错误率和振荡指数返回调整后的 (kp, ki, kd)"""

        # 规则 1：振荡 > 0.6 — 系统在压缩/解压间反复横跳
        # KI 降低到默认值的 (1 - oscillation) 倍，遏制过冲
        # KD 提高到 1.5 倍，利用微分项预测趋势、提前刹车
        if oscillation > 0.6:
            self.ki = max(0.02, self._ki_default * (1.0 - oscillation))
            self.kd = min(0.6, self._kd_default * 1.5)

        # 规则 2：错误率 > 30% — 工具调用大量失败
        # 提高 KP 让系统更积极地压缩上下文，给模型腾出注意力空间
        if error_rate > 0.3:
            self.kp = min(4.0, self._kp_default * 1.5)
        elif error_rate < 0.05:
            self.kp = self._kp_default

        # 规则 3：稳态 — 错误 < 10% 且振荡 < 0.3
        # 一切正常，恢复到最温和的参数，尽量保留更多上下文
        if error_rate < 0.1 and oscillation < 0.3:
            self.kp = self._kp_default
            self.ki = self._ki_default
            self.kd = self._kd_default

        return (self.kp, self.ki, self.kd)

    def reset_to_defaults(self) -> None:
        self.kp = self._kp_default
        self.ki = self._ki_default
        self.kd = self._kd_default
