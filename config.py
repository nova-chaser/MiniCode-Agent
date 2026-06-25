"""
配置加载器 — MiniCode-Lite 的启动入口，负责从环境变量/.env 中读取所有配置。

设计原则：
  - 零配置文件：不需要 YAML/TOML/JSON 配置，只用环境变量 + .env
  - 零交互：不弹配置向导，启动时自动检测一切
  - 兼容多种 API key：同时支持 OPENAI_API_KEY、DEEPSEEK_API_KEY 等

配置优先级：
  环境变量 > .env 文件 > 默认值
  .env 只在环境变量未设置时生效（不会覆盖已有的 env var）

自动检测项：
  1. Provider（OpenAI / Anthropic）→ 根据模型名自动判断
  2. Base URL → DeepSeek 模型自动切换到 api.deepseek.com
  3. 默认模型 → 有 DEEPSEEK_API_KEY 则用 deepseek-v4-flash，否则 gpt-4o-mini
  4. User ID → MINICODE_USER_ID > git config user.email > OS 用户名

Feature Toggle（特性开关）：
  is_enabled("MINICODE_VECTOR_ENABLED", default=True)
  环境变量 "0" / "false" / "no" / "off" 视为禁用，其余视为启用。
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from enum import Enum
from pathlib import Path


# ── Provider 枚举 ───────────────────────────────────────────────────────

class Provider(str, Enum):
    """支持的 API 供应商。

    虽然是字符串枚举，但在 config 中的值是 "openai" / "anthropic"。
    DeepSeek 走 OPENAI 协议（API 兼容 OpenAI Chat Completions）。
    """
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


# ── 配置数据类 ─────────────────────────────────────────────────────────

@dataclass
class Config:
    """MiniCode 的全部启动配置，集中于一个 dataclass。

    创建后不可变（虽然没有 frozen=True，但约定不修改）。
    所有字段都有明确的来源：环境变量或自动检测。
    """
    provider: str           # "openai" | "anthropic"
    model: str              # 如 "deepseek-v4-flash"
    api_key: str            # API 密钥
    base_url: str           # API 服务地址
    max_tokens: int = 4096  # 每次请求最大输出 token
    max_steps: int = 20     # Agent 循环最大步数
    workspace: str = "."    # 工作目录
    stream: bool = True     # 是否使用流式输出（打字机效果）
    user_id: str = ""       # 用户标识（用于记忆隔离）


# ── Provider 检测 ──────────────────────────────────────────────────────

def detect_provider(model: str) -> str:
    """根据模型名前缀自动判断使用哪个 API 供应商。

    规则简单粗暴：
      gpt-* / o1 / o3 → OpenAI
      claude-*        → Anthropic
      其他            → 默认走 OpenAI-compatible（DeepSeek 也用这个）
    """
    m = model.lower()
    if m.startswith("gpt-") or m.startswith("o1") or m.startswith("o3"):
        return Provider.OPENAI
    if m.startswith("claude-"):
        return Provider.ANTHROPIC
    return Provider.OPENAI


# ── .env 加载 ─────────────────────────────────────────────────────────

def _load_dotenv() -> None:
    """加载 .env 文件中的 KEY=VALUE 到 os.environ（仅当未设置时）。

    搜索顺序：CWD/.env → minicode_lite/.env（安装目录自带）
    先找到的生效。

    安全性：不覆盖已存在的环境变量。
    这样"export API_KEY=xxx && minicode" 不会被 .env 覆盖。
    """
    candidates = [Path.cwd() / ".env", Path(__file__).resolve().parent / ".env"]
    env_path = None
    for c in candidates:
        if c.exists():
            env_path = c
            break
    if env_path is None:
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        # 跳过空行和注释
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("\"'")
        # 只在变量未设置时生效（环境变量优先级更高）
        if key and not os.environ.get(key):
            os.environ[key] = value


def _safe_int(env_name: str, default: int) -> int:
    """安全读取整数环境变量，解析失败用默认值。"""
    try:
        return int(os.environ.get(env_name, str(default)))
    except (ValueError, TypeError):
        return default


def _auto_detect_model() -> str:
    """根据可用的 API key 自动推断默认模型。

    逻辑：
      - 有 DEEPSEEK_API_KEY 但没有 OPENAI_API_KEY → deepseek-v4-flash
      - 否则 → gpt-4o-mini（需要 OPENAI_API_KEY）
    """
    if os.environ.get("DEEPSEEK_API_KEY") and not os.environ.get("OPENAI_API_KEY"):
        return "deepseek-v4-flash"
    return "gpt-4o-mini"


def _detect_user_id() -> str:
    """检测用户标识，用于记忆隔离。

    优先级：MINICODE_USER_ID > git config user.email > OS 用户名
    这样同台机器上不同 git 用户有独立的记忆存储。
    """
    env_id = os.environ.get("MINICODE_USER_ID", "")
    if env_id:
        return env_id
    try:
        result = subprocess.run(
            ["git", "config", "user.email"],
            capture_output=True, text=True, timeout=5,
        )
        email = result.stdout.strip()
        if email:
            return email
    except Exception:
        pass
    return os.environ.get("USER", os.environ.get("USERNAME", "unknown"))


def is_enabled(env_var: str, default: bool = True) -> bool:
    """检查特性开关环境变量是否启用。

    用于实现 feature flag 模式：
      is_enabled("MINICODE_VECTOR_ENABLED", default=True)
        → 环境变量未设置 → True
        → MINICODE_VECTOR_ENABLED=0 → False
    """
    val = os.environ.get(env_var, "1" if default else "0").lower()
    return val not in ("0", "false", "no", "off")


# ── 主入口 ────────────────────────────────────────────────────────────

def load_config() -> Config:
    """从环境变量/.env 加载所有配置，返回 Config 对象。

    这是 MiniCode 启动时调用的第一个函数。
    """
    _load_dotenv()

    default_model = _auto_detect_model()
    model = os.environ.get("MINICODE_MODEL", default_model)
    provider = detect_provider(model)

    # 根据 provider 选择 API key 和 base URL
    if provider == Provider.ANTHROPIC:
        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        base_url = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
    else:
        # OpenAI-compatible：兼容 OPENAI_API_KEY 和 DEEPSEEK_API_KEY
        api_key = (
            os.environ.get("OPENAI_API_KEY")
            or os.environ.get("DEEPSEEK_API_KEY")
            or ""
        )
        base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com")
        # DeepSeek 模型自动切换到 DeepSeek 的 API 地址
        if "deepseek" in model:
            base_url = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com")

    return Config(
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url.rstrip("/"),
        max_tokens=_safe_int("MINICODE_MAX_TOKENS", 4096),
        max_steps=_safe_int("MINICODE_MAX_STEPS", 20),
        workspace=str(Path.cwd()),
        stream=os.environ.get("MINICODE_STREAM", "1") not in ("0", "false"),
        user_id=_detect_user_id(),
    )
