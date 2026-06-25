"""
代码感知分词器 — 为记忆系统提供比纯文本分词更好的代码搜索体验。

核心问题：
  传统的空格/标点分词处理 "get_user_by_id" 只会得到一个 token。
  BM25 搜 "user" 找不到包含 "get_user_by_id" 的文档。

解决方案：
  1. snake_case 拆分：get_user_by_id → [get, user, by, id]
  2. camelCase/PascalCase 拆分：HTTPSession → [HTTP, Session]
  3. CJK 字符逐字拆分：用户登录 → [用, 户, 登, 录]
  4. 原始形式永远保留：get_user_by_id 在索引中同时存在完整形式和拆分形式

这样 BM25 搜 "user id" 就能匹配到包含 "get_user_by_id" → "user" + "id" 的文档。

CamelCase 拆分正则：
  r'[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\d|$)'
  拆解：
    [A-Z]?[a-z]+    → 匹配 "Hello" 或 "hello"（可选大写开头 + 小写字母序列）
    [A-Z]+(?=[A-Z][a-z]|\d|$) → 匹配 "HTTP" 这样的全大写序列，
                       条件是后面跟着大写+小写（说明后面是新词）
                       或数字或行尾
  举例：HTTPSessionManager
    → "HTTPSession" → [A-Z]?[a-z]+ 匹配 "Session" → session
    → 剩余 "HTTP" → [A-Z]+(?=[A-Z][a-z]...) 匹配 "HTTP" → http
    → "Manager" → [A-Z]?[a-z]+ 匹配 "Manager" → manager
"""

from __future__ import annotations

import re

# 匹配两种 token 块：
#   [一-鿿＀-￯] → CJK 字符（日文/韩文也会匹配到，但都是逐字拆）
#   [a-zA-Z0-9_]+ → ASCII 标识符块（变量名、函数名等）
_CHUNK_RE = re.compile(r"[一-鿿＀-￯]|[a-zA-Z0-9_]+")

# CamelCase 拆分正则
_CAMEL_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\d|$)")


def tokenize_code(text: str) -> list[str]:
    """对代码文本进行感知分词，主要用于 FTS5 索引和搜索查询处理。

    输入 → 输出示例：
      "get_user_by_id"     → ['get_user_by_id', 'get', 'user', 'by', 'id']
      "HTTPSessionManager"  → ['httpsessionmanager', 'http', 'session', 'manager']
      "用户登录"            → ['用', '户', '登', '录', '用户登录']
      "max_retry_count"    → ['max_retry_count', 'max', 'retry', 'count']

    分类逻辑：
      1. CJK 单字符 → 直接加（每个字独立）
      2. ASCII 块 → 先加完整小写形式，再按 _ 和 CamelCase 拆分加子词
    """
    tokens: list[str] = []

    for match in _CHUNK_RE.finditer(text):
        chunk = match.group()

        # CJK 单字符：逐字加入（日语/韩语同理）
        if len(chunk) == 1 and ord(chunk[0]) > 127:
            tokens.append(chunk)
            continue

        # 1. 完整形式（小写） — 永远保留
        chunk_lower = chunk.lower()
        tokens.append(chunk_lower)

        # 2. 按 _ 拆分（snake_case），再对每个部分做 CamelCase 拆分
        sub_parts: list[str] = []
        for part in chunk.split("_"):
            if not part:
                continue
            sub_parts.extend(_split_camel(part))

        # 3. 加入子词（去重、去空）
        for sp in sub_parts:
            sp = sp.lower()
            if sp and sp not in tokens:
                tokens.append(sp)

    return tokens


def tokenize_natural(text: str) -> list[str]:
    """自然语言分词（向后兼容旧 TF-IDF 分词器）。

    与 tokenize_code 的区别：
      - 不做 CamelCase 拆分（自然语言不会写 HTTPSessionManager）
      - CJK 同样逐字拆分
      - 其余按 _ 拆分
    """
    text_lower = text.lower()
    tokens: list[str] = []

    for match in _CHUNK_RE.finditer(text_lower):
        chunk = match.group()
        if len(chunk) == 1 and ord(chunk[0]) > 127:
            tokens.append(chunk)
        else:
            for part in chunk.split("_"):
                if part:
                    tokens.append(part)

    return tokens


def _split_camel(word: str) -> list[str]:
    """拆分 CamelCase / PascalCase 单词为子部分。

    注意：接收的是原始大小写的 word（不是 lower 过的），
    因为大小写是拆分边界的信息来源。lower 之后再处理结果。
    """
    parts = _CAMEL_RE.findall(word)
    return [p for p in parts if p]
