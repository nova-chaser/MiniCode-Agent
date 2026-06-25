"""
语义化错误分类器 — 用正则模式匹配分析错误消息，分类并推荐恢复策略。

为什么不是让 LLM 分类？
  错误分类需要的是"快"而不是"聪明"。
  正则几十微秒出结果，LLM 调用要几秒钟。
  而且错误消息的格式相对固定（"Permission denied"、"Connection refused"等），
  正则匹配足够准确。

六种错误类别 + 对应的恢复策略：

  NETWORK（网络）
    连接被拒绝、DNS 解析失败...
    → 指数退避重试（等 1s → 2s → 4s 再试）

  PERMISSION（权限）
    denied、403、EACCES...
    → 降级替代方案（换个工具、换个路径做）

  RESOURCE（资源）
    文件不存在、command not found、404...
    → 降级替代方案或跳过

  TIMEOUT（超时）
    timeout、timed out...
    → 等待后重试（可能只是暂时卡住）

  LOGIC（逻辑错误）
    JSON 解析失败、类型错误、无效参数...
    → 立即重试（Agent 可以修正参数）

  UNKNOWN
    匹配不上任何已知模式
    → 立即重试（保守但安全的默认策略）
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class ErrorCategory(Enum):
    """错误语义类别"""
    NETWORK = "network"        # 网络连接问题
    PERMISSION = "permission"  # 权限不足
    RESOURCE = "resource"      # 资源不存在
    LOGIC = "logic"            # 逻辑/参数错误
    TIMEOUT = "timeout"        # 超时
    UNKNOWN = "unknown"        # 无法分类


class RecoveryStrategy(Enum):
    """恢复动作类型"""
    RETRY_EXP_BACKOFF = "retry_exp_backoff"      # 指数退避重试（网络问题）
    RETRY_IMMEDIATE = "retry_immediate"           # 立即重试（参数修正后再调）
    FALLBACK_ALTERNATIVE = "fallback_alternative"  # 降级替代方案
    WAIT_AND_RETRY = "wait_and_retry"             # 等待后重试（超时恢复）
    SKIP = "skip"                                  # 跳过该操作
    ABORT = "abort"                                # 中止（不可恢复）


@dataclass
class ClassifiedError:
    """分类后的错误信息"""
    category: ErrorCategory = ErrorCategory.UNKNOWN
    strategy: RecoveryStrategy = RecoveryStrategy.RETRY_IMMEDIATE
    confidence: float = 0.0    # 0.0 ~ 1.0，匹配子串越长、置信度越高
    context: str = ""          # 调试信息，如 "tool=read_file, matched='connection refused'"


# ── 模式匹配规则表 ───────────────────────────────────────────────────────

# 每条规则：(正则, 分类, 恢复策略)
# 按顺序匹配，先匹配到的生效。注意规则顺序会影响分类结果 —
# 例如 "permission denied" 也会被 LOGIC 的 "denied" 匹配到，
# 但 PERMISSION 规则排在前面，优先匹配。
_PATTERNS: list[tuple[re.Pattern[str], ErrorCategory, RecoveryStrategy]] = [
    # NETWORK — 连接级别错误
    (re.compile(r"(refused|connection.*(reset|refused|close)|unreachable|name or service not known|getaddrinfo|network.*unreachable|no route to host)"),
     ErrorCategory.NETWORK, RecoveryStrategy.RETRY_EXP_BACKOFF),

    # PERMISSION — 权限/鉴权错误
    (re.compile(r"(denied|permission|forbidden|not authorized|eacces|401|403)"),
     ErrorCategory.PERMISSION, RecoveryStrategy.FALLBACK_ALTERNATIVE),

    # RESOURCE — 文件/资源不存在
    (re.compile(r"(not found|no such file|enoent|does not exist|filenotfounderror|no such|not exist|404)"),
     ErrorCategory.RESOURCE, RecoveryStrategy.FALLBACK_ALTERNATIVE),

    # TIMEOUT — 超时错误
    (re.compile(r"(timeout|timed out|timeexpired)"),
     ErrorCategory.TIMEOUT, RecoveryStrategy.WAIT_AND_RETRY),

    # LOGIC — 逻辑/参数/类型错误
    (re.compile(r"(invalid|unexpected|malformed|bad|wrong|expecting|unterminated|jsondecode|typeerror|valueerror|keyerror|indexerror|attributeerror)"),
     ErrorCategory.LOGIC, RecoveryStrategy.RETRY_IMMEDIATE),

    # RESOURCE — 命令未找到
    (re.compile(r"(command not found|not a directory|is a directory)"),
     ErrorCategory.RESOURCE, RecoveryStrategy.SKIP),
]


class ErrorClassifier:
    """语义化错误分类器 — 纯正则，零 LLM 调用。

    置信度计算：
      confidence = min(1.0, len(matched_text) / len(error_msg) + 0.3)
      越长匹配 → 越确定。0.3 是基础置信度（正则写对了总有一定把握）。
    """

    @classmethod
    def classify(cls, error_msg: str, tool_name: str = "") -> ClassifiedError:
        """分析一条错误消息，返回分类结果。

        空消息 → 视为 LOGIC 错误（某个工具没给出有效错误信息）
        """
        if not error_msg:
            return ClassifiedError(
                category=ErrorCategory.LOGIC,
                strategy=RecoveryStrategy.RETRY_IMMEDIATE,
            )

        msg_lower = error_msg.lower()

        # 顺序匹配规则表，找到第一个匹配就返回
        for pattern, cat, strat in _PATTERNS:
            m = pattern.search(msg_lower)
            if m:
                # 置信度 = 匹配长度占比 + 0.3（不超过 1.0）
                confidence = min(1.0, len(m.group()) / max(len(msg_lower), 1) + 0.3)
                return ClassifiedError(
                    category=cat,
                    strategy=strat,
                    confidence=round(confidence, 2),
                    context=f"tool={tool_name}, matched='{m.group()}'",
                )

        # 嗯...这错误消息没见过。标记 UNKNOWN，保守地用立即重试。
        return ClassifiedError(
            category=ErrorCategory.UNKNOWN,
            strategy=RecoveryStrategy.RETRY_IMMEDIATE,
            confidence=0.1,
            context=f"tool={tool_name}",
        )
