"""Sub-Agent execution unit with isolated context and agent loop.

Each SubAgent runs in its own isolated messages[] space with role-filtered tools.
SubAgentPool manages a fixed set of worker identities for concurrent task execution.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any

from .agent_team import AgentIdentity, AgentRole, AgentStatus, TeamRegistry
from .core_types import ToolCall, ToolResult
from .tools import ToolRegistry, ToolCapability


# ── Role → Tool Filter ──────────────────────────────────────────

_ROLE_TOOL_CAPS: dict[AgentRole, set[ToolCapability]] = {
    AgentRole.EXPLORER: {ToolCapability.READ_ONLY},
    AgentRole.IMPLEMENTER: {ToolCapability.READ_ONLY, ToolCapability.CONCURRENCY_SAFE, ToolCapability.DESTRUCTIVE},
    AgentRole.REVIEWER: {ToolCapability.READ_ONLY},
}


def _filter_tools(registry: ToolRegistry, role: AgentRole) -> list[dict[str, Any]]:
    """Build filtered tool schema for a given role."""
    allowed = _ROLE_TOOL_CAPS.get(role, set())
    result: list[dict[str, Any]] = []
    for t in registry._tools.values():
        if t.capability in allowed:
            result.append({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                },
            })
    return result


# ── SubAgent ─────────────────────────────────────────────────────


class SubAgent:
    """Isolated sub-agent execution unit.

    Runs a mini agent-loop with:
    - Independent messages[] (no main-agent context pollution)
    - Role-filtered tool set
    - Fewer max steps (8 vs 20 for main agent)
    - No streaming, no memory persistence
    """

    MAX_STEPS = 8

    def __init__(
        self,
        identity: AgentIdentity,
        adapter: Any,
        registry: ToolRegistry,
        workspace: str = ".",
    ):
        self.identity = identity
        self.adapter = adapter
        self.registry = registry
        self.workspace = workspace
        self._tools_schema = _filter_tools(registry, identity.role)
        self._completed = False
        self._result = ""

    def run(self, task_description: str) -> str:
        """Execute the sub-agent loop and return result string."""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._build_system_prompt()},
            {"role": "user", "content": task_description},
        ]

        for _step in range(self.MAX_STEPS):
            response = self.adapter.chat(messages, self._tools_schema)

            if response["role"] == "assistant":
                content = response.get("content") or ""
                if content.strip():
                    self._result = content.strip()
                    return self._result
                # empty response — nudge
                messages.append({
                    "role": "user",
                    "content": "Continue with a concrete action. "
                               "Return a final answer if the task is done.",
                })
                continue

            if response["role"] == "tool_calls" and response.get("tool_calls"):
                for tc in response["tool_calls"]:
                    tc_obj = ToolCall(
                        id=tc["id"],
                        name=tc["function"]["name"],
                        arguments=tc["function"]["arguments"]
                        if isinstance(tc["function"]["arguments"], dict)
                        else json.loads(tc["function"]["arguments"]),
                    )
                    result = self.registry.execute(tc_obj)
                    messages.append(_tool_call_msg(tc))
                    messages.append(_tool_result_msg(tc["id"], tc["function"]["name"], result.output))
                continue

        # max steps reached
        if self._result:
            return self._result
        return (
            f"Sub-agent '{self.identity.name}' ({self.identity.role.value}) "
            f"reached max steps ({self.MAX_STEPS}) without a final answer."
        )

    def _build_system_prompt(self) -> str:
        tool_names = ", ".join(
            t["function"]["name"] for t in self._tools_schema
        )
        return (
            f"You are a specialized sub-agent. Your role is: {self.identity.role.value}.\n"
            f"Available tools: {tool_names or 'none'}.\n"
            f"Working directory: {self.workspace}\n"
            f"Focus ONLY on the assigned task. Return a clear, concise result.\n"
            f"When the task is complete, provide a final answer — do not ask follow-up questions."
        )


# ── SubAgentPool ─────────────────────────────────────────────────


class SubAgentPool:
    """Fixed-size pool of sub-agent workers.

    Manages:
    - A fixed set of AgentIdentity objects registered with TeamRegistry
    - Thread-safe acquire/release based on role and availability
    - Creating SubAgent instances for acquired identities
    """

    DEFAULT_WORKERS = {
        AgentRole.EXPLORER: 2,
        AgentRole.IMPLEMENTER: 1,
        AgentRole.REVIEWER: 1,
    }

    def __init__(
        self,
        registry: TeamRegistry,
        adapter: Any,
        tools: ToolRegistry,
        workspace: str = ".",
    ):
        self._registry = registry
        self._adapter = adapter
        self._tools = tools
        self._workspace = workspace
        self._lock = threading.Condition()
        self._pool: list[AgentIdentity] = []

    def start(self) -> None:
        """Register all worker identities."""
        for role, count in self.DEFAULT_WORKERS.items():
            for i in range(count):
                agent = AgentIdentity(
                    name=f"{role.value}-{i + 1}",
                    role=role,
                    status=AgentStatus.IDLE,
                )
                self._registry.register_agent(agent)
                self._pool.append(agent)

    def acquire(self, role: AgentRole, timeout: float = 30.0) -> AgentIdentity | None:
        """Acquire an idle agent of the given role. Thread-safe, blocking with timeout."""
        deadline = time.time() + timeout
        with self._lock:
            while True:
                for agent in self._pool:
                    if agent.role == role and agent.is_available():
                        agent.status = AgentStatus.BUSY
                        return agent
                # no agent available — wait for release
                remaining = deadline - time.time()
                if remaining <= 0:
                    return None
                self._lock.wait(timeout=min(remaining, 2.0))

    def release(self, agent: AgentIdentity) -> None:
        """Mark agent as idle and notify waiters."""
        with self._lock:
            agent.status = AgentStatus.IDLE
            self._lock.notify_all()

    def run_task(self, role: AgentRole, task_description: str) -> str:
        """Acquire agent, run task, release. Returns result string."""
        agent = self.acquire(role)
        if agent is None:
            return f"No available {role.value} agent (timed out waiting)."

        try:
            sub = SubAgent(agent, self._adapter, self._tools, self._workspace)
            return sub.run(task_description)
        finally:
            self.release(agent)

    def shutdown(self) -> None:
        """Release all agents and unregister from registry."""
        with self._lock:
            for agent in self._pool:
                self._registry.unregister_agent(agent.agent_id)
            self._pool.clear()
            self._lock.notify_all()


# ── Helpers (duplicated from agent.py to avoid circular imports) ──


def _tool_call_msg(tc: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": tc["id"],
                "type": "function",
                "function": {
                    "name": tc["function"]["name"],
                    "arguments": json.dumps(tc["function"]["arguments"])
                    if not isinstance(tc["function"]["arguments"], str)
                    else tc["function"]["arguments"],
                },
            }
        ],
    }


def _tool_result_msg(tool_call_id: str, name: str, content: str) -> dict[str, Any]:
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "content": content,
        "name": name,
    }
