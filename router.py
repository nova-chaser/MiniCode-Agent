"""
模型路由器 — 根据任务复杂度自动选择最合适的 LLM。

设计思路：
  不是所有任务都需要最强模型。问"现在几点"用 deepseek-v4-flash 就够，
  不需要 deepseek-v4-pro。路由器在"省钱/省时间"和"任务质量"之间做平衡。

复杂度判定（关键词 + 启发式）：
  - SIMPLE: list, show, what is, explain, find, read...
  - COMPLEX: architect, design, build, deploy, refactor, framework...
  - MODERATE: 不匹配任何极端的 → 默认中间

路由策略：
  - SIMPLE/MODERATE → CHEAP tier（便宜、快）
  - COMPLEX → POWERFUL tier（贵、强）
  - 已经在正确 tier 的当前模型 → 保留不动（避免抖动）
  - 需要切换时优先保持同供应商（DeepSeek 切 DeepSeek，OpenAI 切 OpenAI）

路由器的存在意义：
  让用户只用关心"我要用什么模型"（初始选择），
  不用关心"这个任务该用哪个模型"（路由自动判断）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TaskComplexity(str, Enum):
    """任务复杂度等级"""
    SIMPLE = "simple"      # 查看/解释/搜索
    MODERATE = "moderate"   # 一般编程任务
    COMPLEX = "complex"     # 架构设计/重构/部署


class ModelTier(str, Enum):
    """模型价格/性能等级"""
    CHEAP = "cheap"         # 便宜快速：haiku、flash
    POWERFUL = "powerful"   # 强大昂贵：sonnet、pro


# ── 关键词集合 ────────────────────────────────────────────────────────────

# 简单任务关键词 — 基本是查东西、解释东西
_SIMPLE_KEYWORDS = {
    "list", "show", "display", "what is", "explain", "summarize",
    "format", "convert", "count", "search", "find", "read",
}

# 复杂任务关键词 — 涉及系统级设计、重构、部署
_COMPLEX_KEYWORDS = {
    "architect", "design", "build", "develop", "integrate",
    "migrate", "deploy", "automate", "orchestrate", "pipeline",
    "framework", "system", "platform", "infrastructure", "refactor",
}


# ── 内置模型表 ────────────────────────────────────────────────────────────

@dataclass
class _ModelInfo:
    """模型元数据"""
    name: str
    provider: str          # "openai" | "anthropic"
    tier: ModelTier
    context_window: int = 128000


_BUILTIN: dict[str, _ModelInfo] = {
    # CHEAP tier — 日常简单任务
    "gpt-4o-mini":         _ModelInfo("gpt-4o-mini",          "openai",    ModelTier.CHEAP, 128000),
    "deepseek-v4-flash":   _ModelInfo("deepseek-v4-flash",   "openai",    ModelTier.CHEAP, 128000),
    "deepseek-v4-pro":     _ModelInfo("deepseek-v4-pro",     "openai",    ModelTier.POWERFUL, 128000),
    "claude-haiku-3-20240307": _ModelInfo("claude-haiku-3-20240307", "anthropic", ModelTier.CHEAP, 100000),
    "claude-haiku-4-5":    _ModelInfo("claude-haiku-4-5",     "anthropic", ModelTier.CHEAP, 200000),

    # POWERFUL tier — 复杂任务
    "gpt-4o":              _ModelInfo("gpt-4o",               "openai",    ModelTier.POWERFUL, 128000),
    "gpt-4-turbo":         _ModelInfo("gpt-4-turbo",          "openai",    ModelTier.POWERFUL, 128000),
    "claude-sonnet-4-20250514": _ModelInfo("claude-sonnet-4-20250514", "anthropic", ModelTier.POWERFUL, 200000),
    "claude-opus-4-20250514":   _ModelInfo("claude-opus-4-20250514",   "anthropic", ModelTier.POWERFUL, 200000),
}


# ── 复杂度分类 ────────────────────────────────────────────────────────────

def classify_complexity(text: str) -> TaskComplexity:
    """基于关键词 + 输入长度判断任务复杂度。

    评分公式：
      total = complex_keywords × 3           (复杂词权重高)
            + (1 - simple_keywords × 0.3)     (缺少简单词 → 倾向复杂)
            + length_factor × 2               (长文本 → 倾向复杂)

      total >= 4 → COMPLEX
      total >= 2 → MODERATE
      否则 → SIMPLE
    """
    text_lower = text.lower()

    complex_score = sum(1 for kw in _COMPLEX_KEYWORDS if kw in text_lower)
    simple_score = sum(1 for kw in _SIMPLE_KEYWORDS if kw in text_lower)

    # 长度因素：500 字符以上开始加分（长任务通常更复杂）
    length_factor = min(len(text) / 500, 1.0)

    total = complex_score * 3 + max(0, 1 - simple_score * 0.3) + length_factor * 2

    if total >= 4:
        return TaskComplexity.COMPLEX
    if total >= 2:
        return TaskComplexity.MODERATE
    return TaskComplexity.SIMPLE


# ── 路由决策 ──────────────────────────────────────────────────────────────

@dataclass
class RoutingDecision:
    """一次路由决策的结果"""
    complexity: TaskComplexity
    model: str
    tier: ModelTier
    reasoning: str     # 决策理由（用于 debug）


class ModelRouter:
    """根据用户输入复杂度选择最佳模型。

    Usage:
        router = ModelRouter("deepseek-v4-flash", "openai")
        decision = router.route(user_input)
        if decision.model != current_model:
            # 切换模型重新执行
    """

    def __init__(self, current_model: str, current_provider: str = "openai"):
        self._current = current_model
        self._provider = current_provider

    def route(self, user_input: str) -> RoutingDecision:
        """分析用户输入，返回路由决策。"""
        complexity = classify_complexity(user_input)

        # COMPLEX → POWERFUL，其余 → CHEAP
        tier = ModelTier.CHEAP if complexity != TaskComplexity.COMPLEX else ModelTier.POWERFUL

        # 如果当前模型已经在目标 tier，保持不动（避免频繁切换）
        cur_info = _BUILTIN.get(self._current)
        if cur_info and cur_info.tier == tier:
            model = self._current
        else:
            # 找出目标 tier 的候选模型
            candidates = [m for m in _BUILTIN.values() if m.tier == tier]
            # 优先保持同供应商（DeepSeek → DeepSeek, OpenAI → OpenAI）
            same_provider = [m for m in candidates if m.provider == self._provider]
            if same_provider:
                model = same_provider[0].name
            elif candidates:
                model = candidates[0].name
            else:
                model = self._current  # 兜底：保持现状

        return RoutingDecision(
            complexity=complexity,
            model=model,
            tier=tier,
            reasoning=f"Complexity={complexity.value}, provider={self._provider}",
        )

    @staticmethod
    def needs_routing(model: str) -> bool:
        """检查模型是否在注册表中（不在表中的不走路由）。"""
        return model in _BUILTIN


def get_model_info(model: str) -> dict[str, Any] | None:
    """查询模型元数据（tier、provider、context_window）。"""
    info = _BUILTIN.get(model)
    if info is None:
        return None
    return {
        "name": info.name,
        "provider": info.provider,
        "tier": info.tier.value,
        "context_window": info.context_window,
    }
