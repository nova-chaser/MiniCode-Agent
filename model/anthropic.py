from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from ..config import Config


class AnthropicAdapter:
    """Anthropic Messages API 适配器"""

    RETRY_CODES = {429, 500, 502, 503, 504, 529}

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.base_url = cfg.base_url.rstrip("/")

    # ── 非流式 ────────────────────────────────────────────────

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        system, anthy_msgs = self._convert_messages(messages)
        body = self._build_body(anthy_msgs, system, tools, stream=False)
        return self._do_request(body)

    # ── 流式 (SSE) ────────────────────────────────────────────

    def chat_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        system, anthy_msgs = self._convert_messages(messages)
        body = self._build_body(anthy_msgs, system, tools, stream=True)
        data = json.dumps(body).encode()
        req = urllib.request.Request(
            f"{self.base_url}/v1/messages",
            data=data,
            headers={
                "x-api-key": self.cfg.api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
        )

        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    collected_text: list[str] = []
                    tool_blocks: dict[int, dict] = {}  # index → {id, name, input_str}
                    current_event: str | None = None

                    for line in resp:
                        line = line.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue

                        # Anthropic SSE 有 event: 行和数据行
                        if line.startswith("event: "):
                            current_event = line[7:].strip()
                            continue
                        if not line.startswith("data: "):
                            continue

                        try:
                            chunk = json.loads(line[6:])
                        except json.JSONDecodeError:
                            continue

                        evt = current_event or chunk.get("type", "")
                        current_event = None

                        # ── 文本 delta ──
                        if evt in ("content_block_delta",) and chunk.get("delta", {}).get("type") == "text_delta":
                            text = chunk["delta"].get("text", "")
                            if text:
                                collected_text.append(text)
                                if on_text:
                                    on_text(text)

                        # ── tool_use 开始 ──
                        elif evt == "content_block_start":
                            cb = chunk.get("content_block", {})
                            if cb.get("type") == "tool_use":
                                idx = chunk.get("index", 0)
                                tool_blocks[idx] = {
                                    "id": cb["id"],
                                    "name": cb["name"],
                                    "input_str": "",
                                }

                        # ── tool_use 输入 delta ──
                        elif evt == "content_block_delta" and chunk.get("delta", {}).get("type") == "input_json_delta":
                            idx = chunk.get("index", 0)
                            partial = chunk["delta"].get("partial_json", "")
                            if idx in tool_blocks:
                                tool_blocks[idx]["input_str"] += partial

                    # ── 组装结果 ──
                    if tool_blocks:
                        tc_list = []
                        for idx in sorted(tool_blocks.keys()):
                            t = tool_blocks[idx]
                            # 保留为 dict（避免 dumps→loads 往返）
                            try:
                                inp = json.loads(t["input_str"]) if t["input_str"] else {}
                            except json.JSONDecodeError:
                                inp = {}
                            tc_list.append({
                                "id": t["id"],
                                "type": "function",
                                "function": {"name": t["name"], "arguments": inp},
                            })
                        return {
                            "role": "tool_calls",
                            "content": "".join(collected_text) or None,
                            "tool_calls": tc_list,
                        }
                    return {
                        "role": "assistant",
                        "content": "".join(collected_text) or None,
                        "tool_calls": None,
                    }

            except urllib.error.HTTPError as e:
                if e.code in self.RETRY_CODES:
                    time.sleep(2**attempt)
                    continue
                raise

        raise RuntimeError("Anthropic API failed after 3 retries")

    # ── 内部公共 ──

    def _build_body(
        self,
        anthy_msgs: list[dict[str, Any]],
        system: str,
        tools: list[dict[str, Any]] | None,
        stream: bool,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.cfg.model,
            "max_tokens": self.cfg.max_tokens,
            "messages": anthy_msgs,
            "stream": stream,
        }
        if system:
            body["system"] = system
        if tools:
            body["tools"] = self._convert_tools(tools)
        return body

    def _do_request(self, body: dict[str, Any]) -> dict[str, Any]:
        """非流式 HTTP 请求"""
        data = json.dumps(body).encode()
        req = urllib.request.Request(
            f"{self.base_url}/v1/messages",
            data=data,
            headers={
                "x-api-key": self.cfg.api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
        )

        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    raw: dict[str, Any] = json.loads(resp.read())
                    return self._normalize(raw)
            except urllib.error.HTTPError as e:
                if e.code in self.RETRY_CODES:
                    time.sleep(2**attempt)
                    continue
                raise

        raise RuntimeError("Anthropic API failed after 3 retries")

    # ── 消息格式转换: OpenAI → Anthropic ──────────────────────

    def _convert_messages(
        self, messages: list[dict[str, Any]]
    ) -> tuple[str, list[dict[str, Any]]]:
        system_parts: list[str] = []
        converted: list[dict[str, Any]] = []

        for msg in messages:
            role = msg["role"]

            if role == "system":
                if msg.get("content"):
                    system_parts.append(str(msg["content"]))
                continue

            if role == "user":
                converted.append({
                    "role": "user",
                    "content": [
                        {"type": "text", "text": msg.get("content") or ""}
                    ],
                })
                continue

            if role == "assistant":
                blocks: list[dict[str, Any]] = []
                if msg.get("content"):
                    blocks.append({"type": "text", "text": str(msg["content"])})
                for tc in msg.get("tool_calls") or []:
                    blocks.append({
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": tc["function"]["name"],
                        "input": json.loads(tc["function"]["arguments"]),
                    })
                if not blocks:
                    blocks.append({"type": "text", "text": ""})
                converted.append({"role": "assistant", "content": blocks})
                continue

            if role == "tool":
                tool_msg: dict[str, Any] = {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": msg["tool_call_id"],
                            "content": msg.get("content") or "",
                        }
                    ],
                }
                if (
                    converted
                    and converted[-1]["role"] == "user"
                    and any(
                        b.get("type") == "tool_result"
                        for b in converted[-1]["content"]
                    )
                ):
                    converted[-1]["content"].extend(tool_msg["content"])
                else:
                    converted.append(tool_msg)
                continue

        return "\n".join(system_parts), converted

    # ── Tool Schema 转换: OpenAI → Anthropic ──────────────────

    def _convert_tools(
        self, tools: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        result = []
        for t in tools:
            fn = t["function"]
            result.append({
                "name": fn["name"],
                "description": fn.get("description", ""),
                "input_schema": fn["parameters"],
            })
        return result

    # ── 响应归一化: Anthropic → 统一格式 ──────────────────────

    def _normalize(self, raw: dict[str, Any]) -> dict[str, Any]:
        blocks = raw.get("content", [])
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []

        for block in blocks:
            t = block["type"]
            if t == "text":
                text_parts.append(block["text"])
            elif t == "tool_use":
                tool_calls.append({
                    "id": block["id"],
                    "type": "function",
                    "function": {
                        "name": block["name"],
                        "arguments": block["input"],
                    },
                })

        if not tool_calls:
            return {
                "role": "assistant",
                "content": "".join(text_parts) or None,
                "tool_calls": None,
            }

        return {
            "role": "tool_calls",
            "content": "".join(text_parts) or None,
            "tool_calls": tool_calls,
        }
