from __future__ import annotations

from typing import Any, Callable, Protocol


class ModelAdapter(Protocol):
    """统一协议：所有 Provider 适配器实现这个接口"""

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        ...

    def chat_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """流式调用 — 逐 token 回调 on_text，返回归一化结果"""
        ...
