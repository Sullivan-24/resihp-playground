"""Worker-level scheduling policies for the event-driven list scheduler."""

from __future__ import annotations

from collections.abc import Callable

from .plan import B, F, Op, W
from .sim import ListScheduler

OpKey = Callable[[Op], tuple]


class StaticOrderPolicy:
    """Follow a fixed per-worker order, waiting whenever the next op is not ready."""

    def __init__(self, orders: dict[int, list[Op]]):
        self.orders = orders
        self.pos = {wid: 0 for wid in orders}

    def select(self, sched: ListScheduler, wid: int, ready: list[Op]) -> Op | None:
        seq = self.orders.get(wid, [])
        i = self.pos.get(wid, 0)
        if i < len(seq) and seq[i] in ready:
            self.pos[wid] = i + 1
            return seq[i]
        return None


class QuotaPriorityPolicy:
    """Adaptra's two-phase selection (§4.3): forwards only until the warm-up quota
    x_i is reached, then B > F > W, keeping at most x_i forwards awaiting backward.
    `memory_slots` bounds live activations (W releases the rest of an activation)."""

    def __init__(self, quota: dict[int, int], key: OpKey, priority: tuple[str, ...] = (B, F, W),
                 memory_slots: dict[int, int] | None = None):
        self.quota = quota
        self.key = key
        self.priority = priority
        self.memory_slots = memory_slots or {}

    def select(self, sched: ListScheduler, wid: int, ready: list[Op]) -> Op | None:
        st = sched.state[wid]
        quota = min(self.quota[wid], sched.routed_count(wid, F))
        slots = self.memory_slots.get(wid, 1 << 30)
        if st.n_f < quota:
            forwards = [op for op in ready if op.kind == F]
            if forwards and st.live < slots:
                return min(forwards, key=self.key)
            if st.live < slots:
                return None
        for kind in self.priority:
            candidates = [op for op in ready if op.kind == kind]
            if not candidates:
                continue
            if kind == F and (st.n_f - st.n_b >= max(1, quota) or st.live >= slots):
                continue
            return min(candidates, key=self.key)
        return None


class AdaptivePolicy:
    """ResiHP worker policy (AdaPtis-style greedy): alternate F and B so one op's
    transfer overlaps the other's compute, defer W into bubbles, and cap live
    activations by the worker's memory."""

    def __init__(self, cap: dict[int, int], key: OpKey):
        self.cap = cap
        self.key = key

    def select(self, sched: ListScheduler, wid: int, ready: list[Op]) -> Op | None:
        st = sched.state[wid]
        order = (F, B, W) if st.last_kind == B else (B, F, W)
        for kind in order:
            candidates = [op for op in ready if op.kind == kind]
            if not candidates:
                continue
            if kind == F and st.live >= self.cap[wid]:
                continue
            return min(candidates, key=self.key)
        return None
