"""Solver-agnostic scheduling problem extracted from a routed plan (ReCycle Eqs. 1-6)."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..cost import ACT_RELEASED_BY_B, CostModel
from ..executor import TimingModel, replica_counts
from ..plan import B, F, Op, Plan, W


@dataclass
class SchedulingProblem:
    ops: list[Op]
    worker: dict[Op, int]
    duration: dict[Op, float]
    # (pred, succ, lag): start(succ) >= end(pred) + lag
    precedences: list[tuple[Op, Op, float]]
    by_worker: dict[int, list[Op]]
    # Memory change of each op: allocated at its start (F) or released at its end (B, W).
    mem_delta: dict[Op, float]
    mem_at_start: dict[Op, bool]
    mem_limit: dict[int, float]
    tail: dict[int, float]
    staggered: bool
    hint_orders: dict[int, list[Op]] | None = None
    # Worker occupancy of each op: its duration plus, under blocking P2P, the send.
    occupancy: dict[Op, float] = field(default_factory=dict)

    def busy(self, op: Op) -> float:
        return self.occupancy.get(op, self.duration[op])

    def horizon_ms(self) -> float:
        work = sum(self.busy(op) for op in self.ops)
        lags = sum(lag for *_, lag in self.precedences)
        return work + lags + max(self.tail.values(), default=0.0)

    def memory_violations(self, starts: dict[Op, float]) -> set[int]:
        """Workers whose activation memory exceeds the limit under the given start times."""
        bad: set[int] = set()
        for wid, ops in self.by_worker.items():
            limit = self.mem_limit[wid]
            if limit == float("inf"):
                continue
            events = sorted(
                (starts[op] if self.mem_at_start[op] else starts[op] + self.duration[op],
                 0 if self.mem_delta[op] < 0 else 1, self.mem_delta[op])
                for op in ops
            )
            level = 0.0
            for _, _, delta in events:
                level += delta
                if level > limit * (1 + 1e-9):
                    bad.add(wid)
                    break
        return bad

    def times_from_orders(self, orders: dict[int, list[Op]], duration, lag, occupy=None) -> dict[Op, float] | None:
        """Earliest start times of a fixed per-worker order, in the caller's time units
        (so a warm start stays exactly feasible after rounding)."""
        from collections import deque

        occupy = occupy or duration

        incoming: dict[Op, list[tuple[Op, float]]] = {op: [] for op in self.ops}
        for pred, succ, lag_ms in self.precedences:
            incoming[succ].append((pred, lag(lag_ms)))
        nxt: dict[Op, Op] = {}
        indegree = {op: len(incoming[op]) for op in self.ops}
        for ops in orders.values():
            for a, b in zip(ops, ops[1:]):
                nxt[a] = b
                indegree[b] += 1
        outgoing: dict[Op, list[tuple[Op, float]]] = {op: [] for op in self.ops}
        for succ, preds in incoming.items():
            for pred, gap in preds:
                outgoing[pred].append((succ, gap))
        start: dict[Op, float] = {op: 0 for op in self.ops}
        queue = deque(op for op in self.ops if indegree[op] == 0)
        done = 0
        while queue:
            op = queue.popleft()
            done += 1
            finish = start[op] + duration(op)
            for succ, gap in outgoing[op]:
                start[succ] = max(start[succ], finish + gap)
                indegree[succ] -= 1
                if indegree[succ] == 0:
                    queue.append(succ)
            if op in nxt:
                succ = nxt[op]
                start[succ] = max(start[succ], start[op] + occupy(op))
                indegree[succ] -= 1
                if indegree[succ] == 0:
                    queue.append(succ)
        return start if done == len(self.ops) else None


@dataclass
class SolveResult:
    orders: dict[int, list[Op]] | None
    status: str
    objective_ms: float | None = None
    bound_ms: float | None = None
    wall_s: float = 0.0
    backend: str = ""
    notes: list[str] = field(default_factory=list)
    starts_ms: dict[Op, float] | None = None

    @property
    def gap(self) -> float | None:
        if self.objective_ms is None or self.bound_ms is None or self.objective_ms <= 0:
            return None
        return max(0.0, (self.objective_ms - self.bound_ms) / self.objective_ms)


def build_problem(plan: Plan, timing: TimingModel, cost: CostModel, tails: dict[int, float],
                  staggered: bool, enforce_memory: bool,
                  hint_orders: dict[int, list[Op]] | None = None) -> SchedulingProblem:
    ops = list(plan.ops())
    worker = {op: plan.worker_of(op) for op in ops}
    duration = {op: timing.duration(op, worker[op]) for op in ops}
    precedences = []
    for op in ops:
        pred = plan.data_pred(op)
        if pred is not None:
            precedences.append((pred, op, timing.comm(worker[pred], worker[op])))
    by_worker: dict[int, list[Op]] = {wid: [] for wid in plan.workers}
    for op in ops:
        by_worker[worker[op]].append(op)

    replicas = replica_counts(plan)
    mem_delta: dict[Op, float] = {}
    mem_at_start: dict[Op, bool] = {}
    mem_limit: dict[int, float] = {}
    for wid, w in plan.workers.items():
        act = cost.activation_bytes(w.layers, w.tp)
        limit = cost.capacity_bytes() - cost.static_bytes(w.layers, w.tp, replicas[w.layers])
        mem_limit[wid] = limit if enforce_memory else float("inf")
        for op in by_worker[wid]:
            if op.kind == F:
                mem_delta[op], mem_at_start[op] = act, True
            elif op.kind == B:
                freed = act * ACT_RELEASED_BY_B if plan.split_backward else act
                mem_delta[op], mem_at_start[op] = -freed, False
            elif op.kind == W:
                mem_delta[op], mem_at_start[op] = -act * (1 - ACT_RELEASED_BY_B), False
    occupancy = {op: duration[op] + timing.send_block(op, worker[op]) for op in ops}
    return SchedulingProblem(
        occupancy=occupancy,
        ops=ops,
        worker=worker,
        duration=duration,
        precedences=precedences,
        by_worker=by_worker,
        mem_delta=mem_delta,
        mem_at_start=mem_at_start,
        mem_limit=mem_limit,
        tail={wid: tails.get(wid, 0.0) for wid in plan.workers},
        staggered=staggered,
        hint_orders=hint_orders,
    )
