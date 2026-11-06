"""Event-driven list scheduler that turns a routed plan into per-worker orders.

Time advances from event to event (op completions, data arrivals, workers becoming
free), so durations are exact floats. A policy picks the next op for an idle worker;
an optional hook runs before every dispatch round and may reroute ops that have not
started (ResiHP's progress-aware migration).
"""

from __future__ import annotations

import heapq
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from .executor import TimingModel
from .plan import F, Op, Plan, W

EPS = 1e-9


class Deadlock(RuntimeError):
    pass


@dataclass
class WorkerState:
    free_at: float = 0.0
    last_kind: str | None = None
    n_f: int = 0
    n_b: int = 0
    n_w: int = 0
    live: int = 0
    completed_f: int = 0
    ready: dict[Op, float] = field(default_factory=dict)
    pending: set[Op] = field(default_factory=set)


class Policy(Protocol):
    def select(self, sched: ListScheduler, wid: int, ready: list[Op]) -> Op | None: ...


class ListScheduler:
    def __init__(
        self,
        plan: Plan,
        timing: TimingModel,
        policy: Policy,
        hook: Callable[[ListScheduler], None] | None = None,
    ):
        self.plan = plan
        self.timing = timing
        self.policy = policy
        self.hook = hook
        self.state = {wid: WorkerState() for wid in plan.workers}
        self.start: dict[Op, float] = {}
        self.end: dict[Op, float] = {}
        self.exec_worker: dict[Op, int] = {}
        self.orders: dict[int, list[Op]] = {wid: [] for wid in plan.workers}
        self.now = 0.0
        self._heap: list[tuple[float, int, str, object]] = []
        self._seq = 0
        self._dirty: set[int] = set()
        for op in plan.ops():
            self.state[plan.worker_of(op)].pending.add(op)
        for op in plan.ops():
            if plan.data_pred(op) is None:
                self._make_ready(op, plan.route_time.get((op.mb, op.stage), 0.0))

    # ----------------------------------------------------------------- queries
    def pending_count(self, wid: int, kind: str) -> int:
        return sum(1 for op in self.state[wid].pending if op.kind == kind)

    def routed_count(self, wid: int, kind: str) -> int:
        st = self.state[wid]
        done = {F: st.n_f, "B": st.n_b, W: st.n_w}[kind]
        return done + self.pending_count(wid, kind)

    # ----------------------------------------------------------------- actions
    def reroute(self, mb: int, stage: int, new_wid: int) -> None:
        """Move the not-yet-started work of (mb, stage) to `new_wid` at the current time."""
        old_wid = self.plan.routes[mb][stage]
        if old_wid == new_wid:
            return
        ops = [Op(kind, mb, stage) for kind in self.plan.kinds()]
        if any(op in self.start for op in ops):
            raise ValueError(f"cannot reroute ({mb}, {stage}): work already started")
        old, new = self.state[old_wid], self.state[new_wid]
        was_ready = {op: op in old.ready for op in ops}
        for op in ops:
            old.pending.discard(op)
            old.ready.pop(op, None)
            new.pending.add(op)
        self.plan.routes[mb][stage] = new_wid
        self.plan.route_time[(mb, stage)] = self.now
        for op in ops:
            if not was_ready[op]:
                continue
            pred = self.plan.data_pred(op)
            if pred is None:
                arrival = self.now
            else:
                arrival = max(self.end[pred], self.now) + self.timing.comm(self.exec_worker[pred], new_wid)
            self._make_ready(op, arrival)
        self._dirty.add(old_wid)

    def run(self) -> dict[int, list[Op]]:
        total = self.plan.num_ops()
        self._dirty = set(self.plan.workers)
        while True:
            if self.hook is not None:
                self.hook(self)
            for wid in sorted(self._dirty):
                self._dispatch(wid)
            self._dirty.clear()
            if len(self.end) == total:
                break
            if not self._heap:
                raise Deadlock(f"{total - len(self.end)} ops cannot be scheduled")
            t = self._heap[0][0]
            self.now = t
            while self._heap and self._heap[0][0] <= t + EPS:
                time, _, kind, payload = heapq.heappop(self._heap)
                if kind == "done":
                    self._complete(payload, time)
                else:
                    self._dirty.add(payload)
        self.plan.orders = self.orders
        return self.orders

    # ---------------------------------------------------------------- internals
    def _push(self, t: float, kind: str, payload: object) -> None:
        self._seq += 1
        heapq.heappush(self._heap, (t, self._seq, kind, payload))

    def _make_ready(self, op: Op, arrival: float) -> None:
        wid = self.plan.worker_of(op)
        self.state[wid].ready[op] = arrival
        if arrival <= self.now + EPS:
            self._dirty.add(wid)
        else:
            self._push(arrival, "wake", wid)

    def _dispatch(self, wid: int) -> None:
        st = self.state[wid]
        if st.free_at > self.now + EPS or not st.ready:
            return
        ready = [op for op, arrival in st.ready.items() if arrival <= self.now + EPS]
        if not ready:
            return
        op = self.policy.select(self, wid, ready)
        if op is not None:
            self._start(op, wid)

    def _start(self, op: Op, wid: int) -> None:
        st = self.state[wid]
        del st.ready[op]
        st.pending.discard(op)
        end = self.now + self.timing.duration(op, wid)
        self.start[op] = self.now
        self.exec_worker[op] = wid
        self.orders[wid].append(op)
        st.free_at = end + self.timing.send_block(op, wid)
        st.last_kind = op.kind
        if op.kind == F:
            st.n_f += 1
            st.live += 1
        elif op.kind == W:
            st.n_w += 1
        else:
            st.n_b += 1
        self._push(end, "done", op)
        self._push(st.free_at, "wake", wid)

    def _complete(self, op: Op, time: float) -> None:
        self.end[op] = time
        wid = self.exec_worker[op]
        st = self.state[wid]
        if op.kind == F:
            st.completed_f += 1
        if self.plan.releases_activation(op):
            st.live -= 1
        for succ in self.plan.data_succs(op):
            dst = self.plan.worker_of(succ)
            routed = self.plan.route_time.get((succ.mb, succ.stage), 0.0)
            self._make_ready(succ, max(time, routed) + self.timing.comm(wid, dst))
        self._dirty.add(wid)


def local_rank(plan: Plan) -> dict[int, int]:
    """Position of each micro-batch within its source pipeline (for fair interleaving)."""
    counters: dict[int, int] = defaultdict(int)
    rank: dict[int, int] = {}
    for mb in sorted(plan.routes):
        p = plan.mb_pipeline[mb]
        rank[mb] = counters[p]
        counters[p] += 1
    return rank
