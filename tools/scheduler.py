"""
工具调度器 — 决定"什么时候、以什么顺序、用多少并发"来执行一组工具调用。

设计思路：
  Agent 每轮可能产生 N 个工具调用（比如同时读 3 个文件 + 写 1 个文件）。
  调度器的任务是把这些调用按能力标签分成两组，然后：
    - READ_ONLY / CONCURRENCY_SAFE → 扔进线程池并发执行
    - DESTRUCTIVE → 严格排队，一个接一个串行执行

为什么这样做？
  类比操作系统调度：读 = 共享锁（可并），写 = 排他锁（必须串）。
  如果两个写操作同时修改同一个文件，后完成的会覆盖先完成的 → 数据丢失。
  而两个读操作互不干扰，并发执行能大幅减少等待时间。

还有一个附加职责：权限预筛查。
  在真正执行之前，先过一遍权限审查器，被拒绝的调用直接标记失败，
  不等执行到一半才发现权限不够。

read_file 特殊处理：
  同一轮里多次读取同一个文件是常见模式（比如一个 tool call 读前 100 行，
  另一个读后 100 行）。调度器会自动去重 + 结果缓存，避免重复 I/O。
  但写操作会使缓存失效 — 你刚写了文件，之前缓存的读结果可能已经过时。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from ..core_types import ToolCall, ToolResult
from . import ToolCapability, ToolDef, ToolRegistry


class ToolScheduler:
    """工具调度器 — 只读工具并发，写操作串行，含权限预筛查。

    比喻：调度器就像餐厅的厨房调度员
      - 切菜、备料（READ_ONLY）→ 几个厨师同时干，互不干扰
      - 开火炒菜（DESTRUCTIVE）→ 一次只能一个人用灶台，排队来
    """

    def __init__(
        self,
        registry: ToolRegistry,
        max_workers: int = 4,
        permission_reviewer: Any = None,
    ):
        self.registry = registry
        self.max_workers = max_workers
        self._reviewer = permission_reviewer  # HITL 权限审查器，None 表示无需审查

        # read_file 结果缓存：path → ToolResult
        # 同一批调用中多次读同一个文件，只执行一次，其余直接命中缓存
        self._read_cache: dict[str, ToolResult] = {}

    # ── 公开入口 ────────────────���─────────────────────────────────────────────────

    def execute_all(
        self, calls: list[ToolCall]
    ) -> list[ToolResult]:
        """执行一批工具调用，返回结果列表，位置与输入一一对应。

        执行流程（三步）：
          1. 预筛查 — 每个调用先过一遍权限，被拒的直接标记
          2. 分流   — 按能力标签拆成"并发组"和"串行组"
          3. 执行   — 并发组扔线程池，串行组逐个跑
          4. 合流   — 按原始位置填回结果数组，保持顺序不变
        """
        if not calls:
            return []

        # ── 步骤 1：权限预筛查 ──
        # 把明显不允许的调用提前干掉，避免执行到一半才发现权限问题。
        # 用 None 占位，后续按位置填充。
        result: list[ToolResult] = [None] * len(calls)  # type: ignore

        if self._reviewer is not None:
            for i, tc in enumerate(calls):
                tool = self.registry.get(tc.name)
                cap = tool.capability if tool else None
                denial = self._reviewer.review(tc, cap)
                if denial is not None:
                    result[i] = denial  # 被拒了，直接放错误结果

        # ── 步骤 2：分流到并发组和串行组 ──
        # DESTRUCTIVE（写/删/修改）→ 串行组
        # READ_ONLY / CONCURRENCY_SAFE → 并发组

        con_calls: list[ToolCall] = []
        ser_calls: list[ToolCall] = []
        con_positions: list[int] = []   # 记录每个并发调用在原始列表中的位置
        ser_positions: list[int] = []   # 记录每个串行调用在原始列表中的位置

        for i, tc in enumerate(calls):
            if result[i] is not None:
                continue  # 已经被权限审查拒绝了，跳过
            tool = self.registry.get(tc.name)
            cap = tool.capability if tool else ToolCapability.CONCURRENCY_SAFE
            if cap == ToolCapability.DESTRUCTIVE:
                ser_calls.append(tc)
                ser_positions.append(i)
            else:
                con_calls.append(tc)
                con_positions.append(i)

        # ── 步骤 3：执行 ──
        con_results = self._execute_batch(con_calls) if con_calls else []
        ser_results = self._execute_serial(ser_calls) if ser_calls else []

        # ── 步骤 4：按原始位置填充，保证返回顺序与输入一致 ──
        for pos, r in zip(con_positions, con_results):
            result[pos] = r
        for pos, r in zip(ser_positions, ser_results):
            result[pos] = r

        return result

    # ── 并发执行 ──────────────────────────────────────────────────────────────

    def _execute_batch(self, calls: list[ToolCall]) -> list[ToolResult]:
        """用 ThreadPoolExecutor 并发执行一组调用。

        为什么用线程池而非进程池？
          工具大多是 I/O 密集型（读文件、发请求），不是 CPU 密集型。
          线程切换开销小，且能共享内存（缓存字典就是共享状态）。

        read_file 去重：
          同一批调用中可能出现 3 个 "read_file(path='a.py')"，
          只执行第一个，后两个后续从缓存拿。
        """
        if not calls:
            return []

        # 去重：同一路径的 read_file 只保留第一次出现
        dedup: list[ToolCall] = []
        seen_read: dict[str, int] = {}  # path -> 在 dedup 中的索引

        for tc in calls:
            tool = self.registry.get(tc.name)
            if tool and tool.name == "read_file":
                path = tc.arguments.get("path", "")
                if path in seen_read:
                    continue  # 重复读取，跳过
                seen_read[path] = len(dedup)
            dedup.append(tc)

        # 并发度：取 max_workers 和去重后数量的较小值
        worker_count = min(self.max_workers, len(dedup))
        results: list[ToolResult] = [None] * len(dedup)  # type: ignore

        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            # future → 去重列表索引 的映射，as_completed 完成后按位置回填
            future_map = {
                pool.submit(self._execute_one, tc): i
                for i, tc in enumerate(dedup)
            }
            # as_completed: 哪个先完成就先处理哪个，不必等所有都完成
            for future in as_completed(future_map):
                idx = future_map[future]
                try:
                    r = future.result()
                except Exception as e:
                    # 线程池中抛出的异常不会丢失，通过 future.result() 重新抛出
                    r = ToolResult(success=False, output=str(e), tool_name=dedup[idx].name)
                results[idx] = r

                # 成功读完后写缓存，供后续相同 path 的调用命中
                if r.success and r.tool_name == "read_file":
                    self._read_cache[dedup[idx].arguments.get("path", "")] = r

        return results

    # ── 串行执行 ──────────────────────────────────────────────────────────────

    def _execute_serial(self, calls: list[ToolCall]) -> list[ToolResult]:
        """顺序执行一组写/修改操作。

        为什么必须串行？
          想象两个 write_file 同时往同一个文件写内容：
          - 线程 A 写 "hello"
          - 线程 B 写 "world"
          - 最终文件可能是 "hellorld" 或 "hworld" — 完全不可预测
          串行执行保证后一个在前一个完全写完后才开始。

        副作用：写操作后使 read_file 缓存失效。
          write_file('a.py') 之后，之前缓存的 read_file('a.py') 结果已过时，
          必须清除，否则下次读到的是旧内容。
        """
        results: list[ToolResult] = []
        for tc in calls:
            r = self._execute_one(tc)
            results.append(r)
            # 写成功后使缓存失效 — 文件内容已变，旧缓存数据不可靠
            if r.success and self.registry.get(tc.name) and self.registry.get(tc.name).capability == ToolCapability.DESTRUCTIVE:
                path = tc.arguments.get("path", "")
                self._read_cache.pop(path, None)
        return results

    # ── 单次执行 ──────────────────────────────────────────────────────────────

    def _execute_one(self, tc: ToolCall) -> ToolResult:
        """执行单个工具调用，先检查缓存再真正执行。

        缓存命中条件：
          1. 工具是 read_file
          2. path 在之前的调用中已成功读取
        """
        tool = self.registry.get(tc.name)
        if tool and tool.name == "read_file":
            path = tc.arguments.get("path", "")
            if path in self._read_cache:
                cached = self._read_cache[path]
                # 返回缓存内容，duration=0 表示没有实际 I/O
                return ToolResult(
                    success=True,
                    output=cached.output,
                    tool_name=tc.name,
                    duration=0,
                )

        return self.registry.execute(tc)

    # ── 自适应并发 ────────────────────────────────────────────────────────────

    def adjust_max_workers(self, error_rate: float) -> None:
        """根据错误率动态调整并发度。

        逻辑：
          - 错误率 > 30%：说明系统不稳定，减半线程数减少复杂度
          - 错误率 < 10% 且未到上限：慢慢恢复，每次 +1
          - 下限 1，上限 8

        这借鉴了 TCP 拥塞控制的"加性增、乘性减"思想：
          网络不好时快降速（×0.5），网络好时慢恢复（+1）。
        """
        if error_rate > 0.3:
            self.max_workers = max(1, self.max_workers // 2)
        elif error_rate < 0.1 and self.max_workers < 8:
            self.max_workers = min(8, self.max_workers + 1)
