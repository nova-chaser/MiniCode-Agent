"""
OpenAI Chat Completions API 适配器 — 零第三方依赖，只靠 urllib 发 HTTP 请求。

这是 MiniCode 与 LLM 通信的"翻译官"：
  输入：MiniCode 内部的 messages 列表 + tools 定义
  输出：LLM 的回复（文本 + 工具调用），统一为标准格式

为什么自己写而不调 openai SDK？
  MiniCode-Lite 定位是零依赖，SDK 依赖链太重（httpx/pydantic/tqdm...）
  而且 OpenAI-compatible API 协议非常简单，核心就是：
    POST /v1/chat/completions  {"model": "...", "messages": [...], "stream": true/false}

支持两种调用模式：
  - 非流式（chat）：发请求 → 等完整响应 → 一次性返回
  - 流式（chat_stream）：发请求 → 逐行读 SSE → 实时推文本给回调

DeepSeek V4 的 reasoning_content：
  DeepSeek 在思考模式下会在 content 之前先发 reasoning_content（思考链）。
  这个字段必须在下一次请求中原样传回，否则 API 会返回 400 错误。
  所以适配器负责从响应中提取 reasoning_content，并保留在返回的 dict 中。

重试策略：
  遇到 429（限流）/ 5xx（服务端错误）时自动重试，最多 3 次，
  退避时间 = 2^attempt 秒（1s → 2s → 4s）。
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from ..config import Config


class OpenAIAdapter:
    """OpenAI Chat Completions API 适配器。

    设计上完全自包含：接收配置 → 构建请求 → 解析响应 → 输出统一格式。
    不依赖任何第三方 HTTP 库。
    """

    # 可重试的 HTTP 状态码：限流 + 服务端临时故障
    RETRY_CODES = {429, 500, 502, 503, 504}

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.base_url = cfg.base_url

    # ── 非流式调用 ────────────────────────────────────────────────────────────

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """非流式调用：发请求、等完整响应、返回统一格式 dict。

        返回值格式（_normalize 统一处理后）：
          {
            "role": "assistant" | "tool_calls",
            "content": "回复文本" | None,
            "tool_calls": [{"id":..., "type":"function", "function":{...}}] | None,
            "reasoning_content": "思考链文本" | None  (仅 DeepSeek 思考模式)
          }
        """
        body = self._build_body(messages, tools, stream=False)
        data = json.dumps(body).encode()
        req = self._build_request(data)

        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    raw: dict[str, Any] = json.loads(resp.read())
                    return self._normalize(raw)
            except urllib.error.HTTPError as e:
                if e.code in self.RETRY_CODES:
                    # 指数退避：第 1 次等 1s，第 2 次等 2s，第 3 次等 4s
                    time.sleep(2 ** attempt)
                    continue
                # 非可重试错误（如 400、401）→ 直接抛，附带响应体帮助调试
                body = ""
                try:
                    body = e.read().decode("utf-8", errors="replace")
                except Exception:
                    pass
                raise ConnectionError(f"[{e.code}] {body[:500] if body else str(e)}") from None

        raise RuntimeError("OpenAI API failed after 3 retries")

    # ── 流式调用 (SSE) ─────────────────────────────────────────────────────────

    def chat_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """流式调用：逐行解析 SSE 事件，实时回调文本增量，最终返回完整结果。

        SSE 协议格式：
          data: {"choices":[{"delta":{"content":"你"}}]}
          data: {"choices":[{"delta":{"content":"好"}}]}
          data: [DONE]

        tool_calls 的增量传输比较特殊：
          一个 tool_call 可能分多个 chunk 到达：
            chunk 1: delta.tool_calls[0] = {"index":0, "id":"call_xxx", "function":{"name":"read_file"}}
            chunk 2: delta.tool_calls[0] = {"index":0, "function":{"arguments":"{\"path"}}
            chunk 3: delta.tool_calls[0] = {"index":0, "function":{"arguments":"\": \"a.py\"}"}}
          需要按 index 分组拼接 id、name、arguments，最后组装成完整 tool_call。
        """
        body = self._build_body(messages, tools, stream=True)
        data = json.dumps(body).encode()
        req = self._build_request(data)

        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    # collected: 整个流式响应的累积结果
                    collected: dict[str, Any] = {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": None,
                        "reasoning_content": "",
                    }
                    # tool_idx: 按 index 分组拼接 tool_call 增量
                    # index 0 → {id:"call_xxx", name:"read_file", args_str:'{"path":"a.py"}'}
                    tool_idx: dict[int, dict] = {}

                    for line in resp:
                        line = line.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data: "):
                            continue
                        payload = line[6:]  # 去掉 "data: " 前缀
                        if payload == "[DONE]":
                            break
                        try:
                            chunk = json.loads(payload)
                        except json.JSONDecodeError:
                            continue

                        choice = chunk.get("choices", [{}])[0]
                        delta = choice.get("delta", {})

                        # reasoning_content（DeepSeek 思考模式）
                        # 在 content 之前以独立 delta 发送，需要累积收集
                        rc = delta.get("reasoning_content", "") or ""
                        if rc:
                            collected["reasoning_content"] = collected.get("reasoning_content", "") + rc

                        # 文本增量
                        text = delta.get("content", "") or ""
                        if text:
                            collected["content"] = collected.get("content", "") + text
                            if on_text:
                                on_text(text)  # 实时推送给调用方（用于打字机效果）

                        # tool_calls 增量 — 按 index 分组拼接
                        for tc in delta.get("tool_calls") or []:
                            idx = tc.get("index", 0)
                            if idx not in tool_idx:
                                tool_idx[idx] = {"id": "", "name": "", "args_str": ""}
                            t = tool_idx[idx]
                            if tc.get("id"):
                                t["id"] = tc["id"]
                            fn = tc.get("function", {})
                            if fn.get("name"):
                                t["name"] = fn["name"]
                            t["args_str"] += fn.get("arguments", "")

                    # 组装完整的 tool_calls（按 index 排序保证顺序）
                    if tool_idx:
                        tc_list = []
                        for idx in sorted(tool_idx.keys()):
                            t = tool_idx[idx]
                            tc_list.append({
                                "id": t["id"],
                                "type": "function",
                                "function": {"name": t["name"], "arguments": t["args_str"]},
                            })
                        collected["role"] = "tool_calls"
                        collected["tool_calls"] = tc_list

                    return collected

            except urllib.error.HTTPError as e:
                if e.code in self.RETRY_CODES:
                    time.sleep(2 ** attempt)
                    continue
                body = ""
                try:
                    body = e.read().decode("utf-8", errors="replace")
                except Exception:
                    pass
                raise ConnectionError(f"[{e.code}] {body[:500] if body else str(e)}") from None

        raise RuntimeError("OpenAI API failed after 3 retries")

    # ── 内部辅助方法 ───────────────────────────────────────────────────────────

    def _build_body(
        self, messages: list, tools: list | None, stream: bool
    ) -> dict[str, Any]:
        """构建请求 body。流式和非流式共用，只有 stream 字段不同。"""
        body: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "max_tokens": self.cfg.max_tokens,
            "stream": stream,
        }
        if tools:
            body["tools"] = tools
        return body

    def _build_request(self, data: bytes) -> urllib.request.Request:
        """构建 HTTP 请求对象。包含鉴权头和服务地址。"""
        return urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=data,
            headers={
                "Authorization": f"Bearer {self.cfg.api_key}",
                "Content-Type": "application/json",
            },
        )

    def _normalize(self, raw: dict[str, Any]) -> dict[str, Any]:
        """将 OpenAI API 原始响应转换为统一格式。

        OpenAI 格式：
          choices[0].message.tool_calls[] = {id, function: {name, arguments}}

        统一格式（与流式响应 collected 一致）：
          tool_calls[] = {id, type: "function", function: {name, arguments}}
          reasoning_content 单独字段（DeepSeek 专有）
        """
        msg = raw["choices"][0]["message"]
        result: dict[str, Any] = {
            "role": "tool_calls" if msg.get("tool_calls") else "assistant",
            "content": msg.get("content"),
            "tool_calls": [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {
                        "name": tc["function"]["name"],
                        "arguments": tc["function"]["arguments"],
                    },
                }
                for tc in msg["tool_calls"]
            ]
            if msg.get("tool_calls")
            else None,
        }
        # DeepSeek 思考链 — 必须保留并在下次请求中传回
        if msg.get("reasoning_content"):
            result["reasoning_content"] = msg["reasoning_content"]
        return result
