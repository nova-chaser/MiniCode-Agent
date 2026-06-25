"""
多智能体团队注册中心 — 基于"任务认领"模式（Task Claiming Pattern）。

## 设计思路
这是一个轻量级的"黑板架构"（Blackboard Pattern）：
- **主智能体（Main Agent）**：往黑板上发布任务（post_task）
- **子智能体（Sub-Agent）**：从黑板上认领任务（claim_task）、执行、上报结果
- **通信机制**：通过 TeamMessage 事件记录实现，每条 TaskPosting 自带 history 时间线

## 类比理解
想象一个项目看板（Kanban Board）：
1. 项目经理（主智能体）在白板上贴便利贴（任务）
2. 团队成员（子智能体）看到适合自己的任务就认领
3. 完成后标记完成，失败了写明原因
4. 所有操作都有记录，方便追溯
"""

from __future__ import annotations  # 允许在类型提示中使用 forward reference（如 AgentIdentity | None）

import threading  # 线程锁，保证并发安全
import time       # 时间戳
import uuid       # 生成唯一 ID
from dataclasses import dataclass, field  # 数据类装饰器，自动生成 __init__ 等方法
from enum import Enum                     # 枚举基类


# ── 角色与状态枚举 ──────────────────────────────────────────────

class AgentRole(str, Enum):
    """智能体角色类型 — 决定能接什么类型的任务"""
    EXPLORER = "explorer"        # 探索者：只读搜索/分析（不能修改代码）
    IMPLEMENTER = "implementer"   # 执行者：可以修改代码
    REVIEWER = "reviewer"         # 审核者：只读审查代码


class AgentStatus(str, Enum):
    """智能体当前状态 — 决定能不能接新任务"""
    IDLE = "idle"   # 空闲，可以接收新任务
    BUSY = "busy"   # 忙碌中，正在执行任务


class MessageType(str, Enum):
    """消息/事件类型 — 记录任务生命周期的每个关键节点"""
    TASK_POSTED = "task_posted"        # 任务已发布到黑板
    TASK_CLAIMED = "task_claimed"       # 任务被某智能体认领
    TASK_COMPLETED = "task_completed"   # 任务成功完成
    TASK_FAILED = "task_failed"         # 任务执行失败
    STATUS_UPDATE = "status_update"     # 状态更新（预留，用于进度播报）
    HELP_REQUEST = "help_request"       # 求助请求（子智能体搞不定时向主智能体求助）


# ── 数据结构 ──────────────────────────────────────────────────


@dataclass
class TeamMessage:
    """
    团队消息/事件记录。

    每一条消息都保存在 TaskPosting.history 列表中，
    构成任务从发布到完成/失败的完整时间线（审计日志）。

    字段说明：
    - type:       消息类型（发布/认领/完成/失败/求助）
    - task_id:    关联的任务 ID
    - agent_id:   触发此消息的智能体 ID（发布时为空）
    - content:    消息正文（任务描述、结果摘要、错误信息等）
    - timestamp:  时间戳，默认取当前时间
    """
    type: MessageType
    task_id: str
    agent_id: str = ""
    content: str = ""
    timestamp: float = field(default_factory=time.time)


@dataclass
class AgentIdentity:
    """
    智能体身份信息 — 在团队中注册的每一个智能体。

    相当于团队的"成员花名册"条目。

    字段说明：
    - agent_id: 唯一标识，默认用 uuid 生成 8 位短 ID
    - name:     可读名称，方便日志展示
    - role:     角色（探索者/执行者/审核者），决定能认领什么任务
    - status:   当前状态（空闲/忙碌），决定能不能接新任务
    """
    agent_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    name: str = ""
    role: AgentRole = AgentRole.EXPLORER
    status: AgentStatus = AgentStatus.IDLE

    def is_available(self) -> bool:
        """检查智能体是否空闲，可以接新任务"""
        return self.status == AgentStatus.IDLE


@dataclass
class TaskPosting:
    """
    任务张贴单 — 黑板上的一个任务。

    这是整个系统的核心数据结构，每个任务有完整的生命周期：
    open → claimed → completed / failed

    字段说明：
    - task_id:               任务唯一 ID
    - description:           任务描述（自然语言）
    - required_role:         要求的角色，只有匹配的智能体才能认领
    - required_capabilities: 要求的能力列表（预留扩展，当前未启用）
    - status:                任务状态：open → claimed → completed/failed
    - claimed_by:            认领此任务的智能体 ID
    - result:                执行结果（成功时写入）
    - error:                 错误信息（失败时写入）
    - history:               事件时间线，记录任务的所有关键操作
    - posted_at:             发布时间
    """
    task_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    description: str = ""
    required_role: AgentRole = AgentRole.EXPLORER
    required_capabilities: list[str] = field(default_factory=list)
    status: str = "open"          # 状态流转：open → claimed → completed / failed
    claimed_by: str = ""
    result: str = ""
    error: str = ""
    history: list[TeamMessage] = field(default_factory=list)
    posted_at: float = field(default_factory=time.time)

    def _record(self, msg_type: MessageType, agent_id: str = "", content: str = "") -> None:
        """内部方法：往 history 追加一条事件记录"""
        self.history.append(TeamMessage(
            type=msg_type, task_id=self.task_id,
            agent_id=agent_id, content=content,
        ))

    def to_summary(self) -> str:
        """生成任务的可读摘要，用于日志/状态展示"""
        if self.status == "completed":
            return f"[{self.task_id}] {self.required_role.value}: {self.result[:500]}"
        if self.status == "failed":
            return f"[{self.task_id}] {self.required_role.value} FAILED: {self.error[:200]}"
        return f"[{self.task_id}] {self.status}: {self.description[:100]}"


# ── 团队注册中心（黑板）────────────────────────────────────────


class TeamRegistry:
    """
    团队注册中心 — 系统的核心"黑板"。

    ## 职责
    1. **管理智能体**：注册/注销/查询团队成员
    2. **管理任务**：发布/认领/完成/失败，贯穿任务全生命周期
    3. **线程安全**：所有写操作都使用 threading.Lock 保护

    ## 使用模式
    ```python
    registry = get_team_registry()

    # 1. 注册团队成员
    registry.register_agent(AgentIdentity(name="搜索助手", role=AgentRole.EXPLORER))
    registry.register_agent(AgentIdentity(name="代码助手", role=AgentRole.IMPLEMENTER))

    # 2. 主智能体发布任务
    task = registry.post_task("搜索项目中所有 TODO 注释", required_role=AgentRole.EXPLORER)

    # 3. 子智能体认领并执行
    registry.claim_task(task.task_id, agent_id="搜索助手的ID")
    registry.complete_task(task.task_id, result="找到 12 个 TODO")

    # 4. 查看团队状态
    print(registry.format_team_status())
    ```

    ## 线程安全策略
    - 读操作（get_agent, get_task）：不加锁，利用 Python GIL 保证基本安全
    - 写操作（register, claim, complete, fail）：加锁，防止竞态条件
    - 注意：_record() 调用在锁外部，避免消息记录阻塞业务操作
    """

    def __init__(self):
        self._agents: dict[str, AgentIdentity] = {}  # 成员字典：agent_id → 智能体信息
        self._tasks: dict[str, TaskPosting] = {}     # 任务字典：task_id → 任务单
        self._lock = threading.Lock()                 # 线程锁，保护读写安全

    # ── 智能体管理 ──

    def register_agent(self, agent: AgentIdentity) -> None:
        """注册新成员到团队。线程安全。"""
        with self._lock:
            self._agents[agent.agent_id] = agent

    def unregister_agent(self, agent_id: str) -> None:
        """注销成员。pop 第二个参数 None 表示 key 不存在时不报错。"""
        with self._lock:
            self._agents.pop(agent_id, None)

    def get_agent(self, agent_id: str) -> AgentIdentity | None:
        """通过 ID 查找成员，找不到返回 None。只读操作，不加锁。"""
        return self._agents.get(agent_id)

    def get_available_agents(self, role: AgentRole | None = None) -> list[AgentIdentity]:
        """
        获取空闲成员列表。可选的 role 参数用于按角色过滤。

        典型用法：发布任务前，先看看有没有合适的空闲成员。
        """
        with self._lock:
            agents = [a for a in self._agents.values() if a.is_available()]
        if role:
            agents = [a for a in agents if a.role == role]
        return agents

    # ── 任务生命周期（发布→认领→完成/失败）──

    def post_task(
        self,
        description: str,
        required_role: AgentRole = AgentRole.EXPLORER,
        required_capabilities: list[str] | None = None,
    ) -> TaskPosting:
        """
        发布新任务到黑板。返回 TaskPosting 对象，用于后续跟踪。

        required_role 默认为 EXPLORER（安全默认值），
        这意味着如果不指定角色，任务默认只要求"搜索/分析"能力。
        """
        task = TaskPosting(
            description=description,
            required_role=required_role,
            required_capabilities=required_capabilities or [],
        )
        task._record(MessageType.TASK_POSTED, content=description)
        with self._lock:
            self._tasks[task.task_id] = task
        return task

    def claim_task(self, task_id: str, agent_id: str) -> bool:
        """
        智能体认领任务。返回 True 表示认领成功。

        校验逻辑（四重检查）：
        1. 任务和智能体必须存在
        2. 任务必须是 "open" 状态（未被其他人认领）
        3. 智能体的角色必须匹配任务要求的角色
        4. 能力过滤（当前预留，未实际校验）

        注意：智能体的"空闲"状态由上层的 SubAgentPool.acquire() 管理，
        该方法调用前已经确保智能体可用。
        """
        with self._lock:
            task = self._tasks.get(task_id)
            agent = self._agents.get(agent_id)

            if not task or not agent:
                return False
            if task.status != "open":
                return False
            if task.required_role != agent.role:
                return False
            for cap in task.required_capabilities:
                pass  # 预留：未来可按能力标签过滤

            task.status = "claimed"
            task.claimed_by = agent_id

        task._record(MessageType.TASK_CLAIMED, agent_id=agent_id,
                     content=f"Claimed by {agent.name or agent_id}")
        return True

    def complete_task(self, task_id: str, result: str) -> bool:
        """
        标记任务为完成，写入结果，释放智能体状态为 IDLE。

        只允许从 "claimed" 状态转换到 "completed"，
        如果任务已经是其他状态则拒绝操作。
        """
        with self._lock:
            task = self._tasks.get(task_id)
            if not task or task.status != "claimed":
                return False
            agent = self._agents.get(task.claimed_by)
            if agent:
                agent.status = AgentStatus.IDLE  # 释放智能体，恢复空闲
            task.status = "completed"
            task.result = result
        task._record(MessageType.TASK_COMPLETED, agent_id=task.claimed_by, content=result[:200])
        return True

    def fail_task(self, task_id: str, error: str) -> bool:
        """
        标记任务为失败，记录错误信息，释放智能体状态为 IDLE。

        与 complete_task 对称：无论成功还是失败，都会释放智能体资源。
        """
        with self._lock:
            task = self._tasks.get(task_id)
            if not task or task.status != "claimed":
                return False
            agent = self._agents.get(task.claimed_by)
            if agent:
                agent.status = AgentStatus.IDLE  # 释放智能体，恢复空闲
            task.status = "failed"
            task.error = error
        task._record(MessageType.TASK_FAILED, agent_id=task.claimed_by, content=error[:200])
        return True

    # ── 求助机制（跨智能体协作）──

    def request_help(self, task_id: str, agent_id: str, message: str) -> bool:
        """
        子智能体在执行任务时遇到困难，向主智能体发起求助。

        这个机制允许：
        - 子智能体在工作中发现需要其他角色协助时，发出求助信号
        - 主智能体收到求助后可以重新分配任务或派其他智能体协助
        - 消息记录在任务的 history 中，便于追溯
        """
        task = self._tasks.get(task_id)
        if not task:
            return False
        task._record(MessageType.HELP_REQUEST, agent_id=agent_id, content=message)
        return True

    # ── 查询接口 ──

    def get_task(self, task_id: str) -> TaskPosting | None:
        """按 ID 查询任务，找不到返回 None。"""
        return self._tasks.get(task_id)

    def get_team_status(self) -> dict:
        """
        获取团队整体状态快照。

        返回示例：
        {
            "agents": {"abc123": {"name": "搜索助手", "role": "explorer", "status": "busy"}},
            "tasks": {"open": 3, "claimed": 1, "completed": 5, "failed": 0}
        }
        """
        with self._lock:
            task_counts = {"open": 0, "claimed": 0, "completed": 0, "failed": 0}
            for t in self._tasks.values():
                task_counts[t.status] = task_counts.get(t.status, 0) + 1
            return {
                "agents": {
                    aid: {"name": a.name, "role": a.role.value, "status": a.status.value}
                    for aid, a in self._agents.items()
                },
                "tasks": task_counts,
            }

    def format_team_status(self) -> str:
        """
        将团队状态格式化为可读的文本，适合打印到终端。

        输出示例：
        Team: 3 agents | Tasks: 2 open, 5 done, 0 failed
          [busy] 搜索助手(explorer) → 搜索所有 TODO 注释
          [idle] 代码助手(implementer)
          [idle] 审核助手(reviewer)
        """
        status = self.get_team_status()
        lines = [
            f"Team: {len(status['agents'])} agents | "
            f"Tasks: {status['tasks'].get('open', 0)} open, "
            f"{status['tasks'].get('completed', 0)} done, "
            f"{status['tasks'].get('failed', 0)} failed",
        ]
        for aid, info in status["agents"].items():
            task_info = ""
            for t in self._tasks.values():
                if t.claimed_by == aid and t.status == "claimed":
                    task_info = f" → {t.description[:50]}"
                    break
            lines.append(f"  [{info['status']}] {info['name']}({info['role']}){task_info}")
        return "\n".join(lines)


# ── 单例模式（Singleton）───────────────────────────────────────
#
# 为什么需要单例？
# 整个应用只需要一个团队注册中心，所有模块共享同一个实例。
# 这样可以保证：
# 1. 智能体列表全局一致（一处注册，处处可见）
# 2. 任务状态全局同步（一处更新，处处反映）
# 3. 避免多个注册中心实例之间的状态不一致

_team_registry: TeamRegistry | None = None  # 模块级私有变量，存储唯一实例


def get_team_registry() -> TeamRegistry:
    """
    获取团队注册中心的唯一实例（懒初始化）。

    懒加载（Lazy Initialization）模式：
    - 第一次调用时才创建实例，而不是模块导入时就创建
    - 好处：避免导入时的副作用，只在真正需要时才初始化

    使用方式：
        from agent_team import get_team_registry
        registry = get_team_registry()
    """
    global _team_registry
    if _team_registry is None:
        _team_registry = TeamRegistry()
    return _team_registry


def reset_team_registry() -> None:
    """
    重置注册中心（主要用于测试）。

    将单例设为 None，下次调用 get_team_registry() 时会重新创建。
    这样每个测试用例可以从干净的状态开始，互不干扰。
    """
    global _team_registry
    _team_registry = None
