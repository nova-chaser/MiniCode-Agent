from __future__ import annotations

from .classifier import ClassifiedError, ErrorCategory, RecoveryStrategy


class NudgeGenerator:
    """上下文感知的恢复提示生成器"""

    _TEMPLATES: dict[tuple[ErrorCategory, RecoveryStrategy], str] = {
        (ErrorCategory.NETWORK, RecoveryStrategy.RETRY_EXP_BACKOFF):
            "Network error ({context}). Retrying with backoff — this may resolve if transient.",
        (ErrorCategory.NETWORK, RecoveryStrategy.FALLBACK_ALTERNATIVE):
            "Network error ({context}). Try using a different URL or check connectivity.",
        (ErrorCategory.PERMISSION, RecoveryStrategy.FALLBACK_ALTERNATIVE):
            "Permission error ({context}). Try a different file path or approach.",
        (ErrorCategory.RESOURCE, RecoveryStrategy.FALLBACK_ALTERNATIVE):
            "Resource not found ({context}). Double-check the path or try an alternative.",
        (ErrorCategory.RESOURCE, RecoveryStrategy.SKIP):
            "Resource unavailable ({context}). Skip this and move on.",
        (ErrorCategory.LOGIC, RecoveryStrategy.RETRY_IMMEDIATE):
            "Argument error ({context}). Fix the arguments and retry.",
        (ErrorCategory.TIMEOUT, RecoveryStrategy.WAIT_AND_RETRY):
            "Operation timed out ({context}). Wait a moment and retry.",
        (ErrorCategory.TIMEOUT, RecoveryStrategy.RETRY_EXP_BACKOFF):
            "Timeout ({context}). Retrying with backoff.",
        (ErrorCategory.UNKNOWN, RecoveryStrategy.RETRY_IMMEDIATE):
            "Tool error ({context}). Check the inputs and retry or use a different approach.",
    }

    _DEFAULT = "An error occurred ({context}). Check inputs and retry, or try a different approach."

    @classmethod
    def generate(cls, err: ClassifiedError, retry_count: int = 0) -> str:
        template = cls._TEMPLATES.get((err.category, err.strategy), cls._DEFAULT)
        msg = template.format(context=err.context or err.category.value)

        if retry_count > 1:
            msg += f" (retry {retry_count})"

        return msg
