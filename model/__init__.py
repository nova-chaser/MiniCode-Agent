from __future__ import annotations

from ..config import Config, Provider
from .base import ModelAdapter


def create_adapter(cfg: Config) -> ModelAdapter:
    """工厂方法：根据配置创建对应适配器"""
    if cfg.provider == Provider.OPENAI:
        from .openai import OpenAIAdapter

        return OpenAIAdapter(cfg)
    elif cfg.provider == Provider.ANTHROPIC:
        from .anthropic import AnthropicAdapter

        return AnthropicAdapter(cfg)
    raise ValueError(f"Unsupported provider: {cfg.provider}")
