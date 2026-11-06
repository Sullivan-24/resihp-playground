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
    hint: dict[Op, float] | None = None

    def horizon_ms(self) -> float:
        work = sum(self.duration.values())
        lags = sum(lag for *_, lag in self.precedences)
        return work + lags + max(self.tail.values(), default=0.0)


@dataclass
class SolveResult:
    orders: dict[int, list[Op]] | None
    status: str
    objective_ms: float | None = None
    bound_ms: float | None = None
    wall_s: float = 0.0
    backend: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def gap(self) -> float | None:
        if self.objective_ms is None or self.bound_ms is None or self.objective_ms <= 0:
            return None
        return max(0.0, (self.objective_ms - self.bound_ms) / self.objective_ms)


def build_problem(plan: Plan, timing: TimingModel, cost: CostModel, tails: dict[int, float],
                  staggered: bool, enforce_memory: bool, hint: dict[Op, float] | None = None) -> SchedulingProblem:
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
    return SchedulingProblem(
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
        hint=hint,
    )
