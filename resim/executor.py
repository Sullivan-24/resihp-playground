"""Ground-truth executor: replays a plan's per-worker orders under true costs.

Start times follow the paper's Eq. 2: an op starts once its data dependency has
arrived (producer end + P2P time, never before the route was decided) and its
predecessor in the worker's order has released the worker.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

from .cluster import Cluster
from .cost import ACT_RELEASED_BY_B, CostModel
from .plan import B, F, Op, Plan, W


class TimingModel:
    """Durations and transfer times of a plan's ops under one view of the cluster."""

    def __init__(self, plan: Plan, cluster: Cluster, cost: CostModel, *, blocking: bool):
        self.plan = plan
        self.cluster = cluster
        self.cost = cost
        self.blocking = blocking
        self._stage_times = {
            wid: cost.stage_times(w.layers, w.tp).scaled(cluster.worker_slowdown(w.gpus))
            for wid, w in plan.workers.items()
        }
        self._node = {wid: cluster.node(w.gpus[0]) for wid, w in plan.workers.items()}
        self._slot = {wid: (w.gpus[0][0], w.gpus[0][1]) for wid, w in plan.workers.items()}
        self._comm: dict[tuple[int, int], float] = {}

    def duration(self, op: Op, wid: int) -> float:
        t = self._stage_times[wid]
        if op.kind == F:
            return t.f
        if op.kind == B:
            return t.b if self.plan.split_backward else t.b + t.w
        return t.w

    def comm(self, src: int, dst: int) -> float:
        if src == dst:
            return 0.0
        key = (src, dst)
        if key not in self._comm:
            a, b = self.plan.workers[src], self.plan.workers[dst]
            link = self.cluster.link_fault(self._slot[src], self._slot[dst])
            ms = self.cost.p2p_ms(a.tp, b.tp, self._node[src] == self._node[dst], link)
            if src in self.plan.delegated_workers or dst in self.plan.delegated_workers:
                ms += self.cost.host_staging_ms()
            self._comm[key] = ms
        return self._comm[key]

    def send_block(self, op: Op, src: int) -> float:
        if not self.blocking or src in self.plan.delegated_workers:
            return 0.0
        consumer = self.plan.sends_to(op)
        if consumer is None:
            return 0.0
        return self.comm(src, self.plan.worker_of(consumer))


@dataclass
class Trace:
    start: dict[Op, float]
    end: dict[Op, float]
    makespan: float
    busy: dict[int, float]
    first: dict[int, float]
    last: dict[int, float]
    static_bytes: dict[int, float]
    peak_bytes: dict[int, float]
    memory: dict[int, list[tuple[float, float]]] = field(default_factory=dict)
    deadlock: bool = False
    unscheduled: int = 0


def replica_counts(plan: Plan) -> Counter[tuple[int, int]]:
    """Number of workers holding each layer range (DP replicas for gradient sync)."""
    return Counter(w.layers for w in plan.workers.values())


def replay(plan: Plan, timing: TimingModel, cost: CostModel) -> Trace:
    position: dict[Op, tuple[int, int]] = {}
    for wid, ops in plan.orders.items():
        for idx, op in enumerate(ops):
            position[op] = (wid, idx)

    all_ops = list(plan.ops())
    indegree: dict[Op, int] = {}
    data_ready: dict[Op, float] = {}
    order_ready: dict[Op, float] = {}
    queue: deque[Op] = deque()
    for op in all_ops:
        if op not in position:
            continue
        pred = plan.data_pred(op)
        degree = (pred is not None) + (position[op][1] > 0)
        indegree[op] = degree
        if pred is None:
            data_ready[op] = plan.route_time.get((op.mb, op.stage), 0.0)
        if degree == 0:
            queue.append(op)

    start: dict[Op, float] = {}
    end: dict[Op, float] = {}
    while queue:
        op = queue.popleft()
        wid = position[op][0]
        t0 = max(data_ready.get(op, 0.0), order_ready.get(op, 0.0))
        t1 = t0 + timing.duration(op, wid)
        start[op], end[op] = t0, t1

        for succ in plan.data_succs(op):
            if succ not in indegree:
                continue
            dst = plan.worker_of(succ)
            routed = plan.route_time.get((succ.mb, succ.stage), 0.0)
            data_ready[succ] = max(t1, routed) + timing.comm(wid, dst)
            indegree[succ] -= 1
            if indegree[succ] == 0:
                queue.append(succ)
        idx = position[op][1]
        ops = plan.orders[wid]
        if idx + 1 < len(ops):
            nxt = ops[idx + 1]
            order_ready[nxt] = t1 + timing.send_block(op, wid)
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)

    unscheduled = len(all_ops) - len(start)
    makespan = max(end.values(), default=0.0)
    busy: dict[int, float] = {}
    first: dict[int, float] = {}
    last: dict[int, float] = {}
    for wid, ops in plan.orders.items():
        done = [op for op in ops if op in start]
        if not done:
            continue
        busy[wid] = sum(end[op] - start[op] for op in done)
        first[wid] = min(start[op] for op in done)
        last[wid] = max(end[op] for op in done)

    replicas = replica_counts(plan)
    static: dict[int, float] = {}
    peak: dict[int, float] = {}
    memory: dict[int, list[tuple[float, float]]] = {}
    for wid, worker in plan.workers.items():
        static[wid] = cost.static_bytes(worker.layers, worker.tp, replicas[worker.layers])
        act = cost.activation_bytes(worker.layers, worker.tp)
        events: list[tuple[float, int, float]] = []
        for op in plan.orders.get(wid, []):
            if op not in start:
                continue
            if op.kind == F:
                events.append((start[op], 1, act))
            elif op.kind == B:
                freed = act * ACT_RELEASED_BY_B if plan.split_backward else act
                events.append((end[op], 0, -freed))
            elif op.kind == W:
                events.append((end[op], 0, -act * (1 - ACT_RELEASED_BY_B)))
        events.sort()
        level = static[wid]
        top = level
        curve = [(0.0, level)]
        for t, _, delta in events:
            level += delta
            top = max(top, level)
            curve.append((t, level))
        peak[wid] = top
        memory[wid] = curve

    return Trace(
        start=start,
        end=end,
        makespan=makespan,
        busy=busy,
        first=first,
        last=last,
        static_bytes=static,
        peak_bytes=peak,
        memory=memory,
        deadlock=unscheduled > 0,
        unscheduled=unscheduled,
    )
