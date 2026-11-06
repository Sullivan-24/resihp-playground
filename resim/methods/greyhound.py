"""Greyhound / Falcon (Wu et al., ATC'25): multi-level fail-slow mitigation.

S1 ignore; S2 redistribute micro-batches across DP groups (Eq. 1:
min max_i m_i t_i, sum m_i = M); S3 adjust the topology, consolidating stragglers
into as few stage workers as possible (interior stages preferred) before S2;
S4 checkpoint-and-restart without the slow replicas. The ski-rental planner
escalates S1 -> S4 over time (timeline mode); a static snapshot reports the best
steady-state level. Fail-stop is not Greyhound's scope: it falls back to
checkpoint-restart on healthy replicas.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence

from ..cluster import Cluster, GpuId
from ..executor import TimingModel, replay
from ..metrics import compute_metrics
from ..plan import Plan
from .base import (
    Context,
    Method,
    PipelineLayout,
    assign_microbatches,
    base_split,
    build_plan,
    split_evenly,
    static_orders,
    surviving_replicas,
    uniform_partition,
)


def minmax_allocation(total: int, per_mb_time: Sequence[float], minimum: int = 1) -> list[int]:
    """Exact solution of min max_i m_i t_i with sum m_i = total and m_i >= minimum."""
    n = len(per_mb_time)
    counts = [minimum] * n
    heap = [((minimum + 1) * t, i) for i, t in enumerate(per_mb_time)]
    heapq.heapify(heap)
    for _ in range(total - minimum * n):
        _, i = heapq.heappop(heap)
        counts[i] += 1
        heapq.heappush(heap, ((counts[i] + 1) * per_mb_time[i], i))
    return counts


def layouts_for(groups: dict[int, list[tuple[GpuId, ...]]], counts: Sequence[int],
                layers: list[tuple[int, int]]) -> list[PipelineLayout]:
    mbs = assign_microbatches(counts)
    return [
        PipelineLayout(pipeline=d, stage_gpus=stages, layers=list(layers), mbs=mbs[i])
        for i, (d, stages) in enumerate(groups.items())
        if counts[i] > 0
    ]


def estimate_iteration(ctx: Context, view: Cluster, layouts: list[PipelineLayout], split: bool) -> float:
    plan = build_plan("estimate", layouts, split)
    static_orders(plan, ctx.scenario.parallel.schedule)
    trace = replay(plan, TimingModel(plan, view, ctx.cost, blocking=ctx.blocking), ctx.cost)
    return compute_metrics(plan, trace, ctx.scenario, ctx.cost, view).iteration_ms


def per_microbatch_time(ctx: Context, view: Cluster, stages: list[tuple[GpuId, ...]],
                        layers: list[tuple[int, int]], split: bool) -> float:
    """Profiled per-micro-batch time of one DP group (slope of its pipeline makespan)."""
    pp = len(stages)
    lo, hi = 2 * pp, 4 * pp
    times = []
    for n in (lo, hi):
        layout = PipelineLayout(pipeline=0, stage_gpus=stages, layers=layers, mbs=list(range(n)))
        plan = build_plan("profile", [layout], split)
        static_orders(plan, ctx.scenario.parallel.schedule)
        times.append(replay(plan, TimingModel(plan, view, ctx.cost, blocking=ctx.blocking), ctx.cost).makespan)
    return (times[1] - times[0]) / (hi - lo)


def consolidate_stragglers(view: Cluster, groups: dict[int, list[tuple[GpuId, ...]]]) -> dict[int, list[tuple[GpuId, ...]]] | None:
    """S3: swap slow GPUs into ceil(#slow / tp) stage workers, interior stages first."""
    slow = view.slow_gpus()
    present = {g for stages in groups.values() for gpus in stages for g in gpus}
    slow = {g: s for g, s in slow.items() if g in present}
    if len(slow) < 2:
        return None
    tp = view.tp
    holders = {(d, s) for d, stages in groups.items() for s, gpus in enumerate(stages) if any(g in slow for g in gpus)}
    needed = math.ceil(len(slow) / tp)
    if len(holders) <= needed:
        return None
    pp = len(next(iter(groups.values())))
    interior = [s for s in range(pp) if 0 < s < pp - 1] or list(range(pp))
    by_load = sorted(groups, key=lambda d: -sum(g in slow for gpus in groups[d] for g in gpus))
    targets = [(d, s) for d in by_load for s in interior][:needed]

    new = {d: [list(gpus) for gpus in stages] for d, stages in groups.items()}
    slow_order = sorted(slow, key=lambda g: -slow[g])
    target_slots = [(d, s, i) for (d, s) in targets for i in range(tp)]
    location = {g: (d, s, i) for d, stages in new.items() for s, gpus in enumerate(stages) for i, g in enumerate(gpus)}
    for g, (td, ts, ti) in zip(slow_order, target_slots):
        sd, ss, si = location[g]
        displaced = new[td][ts][ti]
        new[td][ts][ti], new[sd][ss][si] = g, displaced
        location[g], location[displaced] = (td, ts, ti), (sd, ss, si)
    return {d: [tuple(gpus) for gpus in stages] for d, stages in new.items()}


class Greyhound(Method):
    name = "greyhound"
    label = "Greyhound"
    summary = (
        "Multi-level fail-slow mitigation: micro-batch redistribution across DP groups (S2), "
        "straggler consolidation by topology adjustment (S3), checkpoint-restart (S4)."
    )
    knowledge = "fail-slow after detection (BOCD + validation); fail-stop handled by checkpoint-restart"

    def __init__(self, level: str | None = None):
        # None picks the best steady-state level; timeline mode pins the level the
        # ski-rental planner has escalated to.
        self.level = level

    def candidates(self, ctx: Context) -> list[tuple[str, list[PipelineLayout], str]]:
        p = ctx.scenario.parallel
        view = ctx.belief(knows_slow=True, knows_links=True)
        split = base_split(ctx)
        layers = uniform_partition(ctx.scenario.model.num_layers, p.pp)
        replicas = surviving_replicas(ctx)
        total = p.global_microbatches
        groups = {d: [tuple(ctx.truth.group(d, s)) for s in range(p.pp)] for d in replicas}

        options: list[tuple[str, list[PipelineLayout], str]] = []
        even = split_evenly(total, len(replicas))
        options.append(("S1", layouts_for(groups, even, layers), f"even split {even}"))

        times = [per_microbatch_time(ctx, view, groups[d], layers, split) for d in replicas]
        counts = minmax_allocation(total, times)
        options.append(("S2", layouts_for(groups, counts, layers),
                        f"per-micro-batch time {[round(t, 1) for t in times]} ms -> micro-batches {counts}"))

        merged = consolidate_stragglers(view, groups)
        if merged is not None:
            times3 = [per_microbatch_time(ctx, view, merged[d], layers, split) for d in replicas]
            counts3 = minmax_allocation(total, times3)
            options.append(("S3", layouts_for(merged, counts3, layers),
                            f"stragglers consolidated; micro-batches {counts3}"))

        slow = view.slow_gpus()
        clean = [d for d in replicas if not any(g in slow for gpus in groups[d] for g in gpus)]
        if slow and clean and len(clean) < len(replicas):
            counts4 = split_evenly(total, len(clean))
            options.append(("S4", layouts_for({d: groups[d] for d in clean}, counts4, layers),
                            f"restart without slow replicas on {clean}"))
        return options

    def plan(self, ctx: Context) -> Plan:
        p = ctx.scenario.parallel
        replicas = surviving_replicas(ctx)
        if not replicas:
            return Plan.infeasible(self.name, "every DP replica lost a GPU; Greyhound cannot tolerate fail-stop")
        view = ctx.belief(knows_slow=True, knows_links=True)
        split = base_split(ctx)
        options = self.candidates(ctx)
        scored = [(estimate_iteration(ctx, view, layouts, split), level, layouts, note) for level, layouts, note in options]
        pinned = [item for item in scored if item[1] == self.level]
        best = pinned[0] if pinned else min(scored, key=lambda item: item[0])
        plan = build_plan(self.name, best[2], split)
        static_orders(plan, p.schedule)
        if len(replicas) < p.dp:
            plan.decisions.append(f"Fail-stop: checkpoint-restart on DP replicas {replicas}.")
        for estimate, level, _, note in scored:
            plan.decisions.append(f"{level}: {note} (estimated {estimate:.1f} ms)")
        plan.decisions.append(f"Chosen level: {best[1]}.")
        plan.meta["level"] = best[1]
        return plan


class GreyhoundOracle(Greyhound):
    name = "greyhound_oracle"
    label = "Greyhound (oracle)"
    summary = "Greyhound with micro-batch counts tuned against the ground-truth simulator: its best possible case."
    knowledge = "full ground truth (upper bound for Greyhound)"

    def plan(self, ctx: Context) -> Plan:
        base = super().plan(ctx)
        if not base.feasible:
            return base
        split = base.split_backward
        groups: dict[int, list[tuple[GpuId, ...]]] = {}
        counts: dict[int, int] = {}
        for mb, route in base.routes.items():
            d = base.mb_pipeline[mb]
            groups.setdefault(d, [base.workers[w].gpus for w in route])
            counts[d] = counts.get(d, 0) + 1
        order = sorted(groups)
        layers = base.stage_layers[order[0]]
        current = [counts[d] for d in order]
        best_time = estimate_iteration(ctx, ctx.truth, layouts_for({d: groups[d] for d in order}, current, layers), split)
        improved = True
        while improved:
            improved = False
            for i in range(len(order)):
                for j in range(len(order)):
                    if i == j or current[i] <= 1:
                        continue
                    trial = list(current)
                    trial[i] -= 1
                    trial[j] += 1
                    t = estimate_iteration(ctx, ctx.truth, layouts_for({d: groups[d] for d in order}, trial, layers), split)
                    if t < best_time - 1e-9:
                        best_time, current, improved = t, trial, True
        plan = build_plan(self.name, layouts_for({d: groups[d] for d in order}, current, layers), split)
        static_orders(plan, ctx.scenario.parallel.schedule)
        plan.decisions = base.decisions + [f"Oracle tuning: micro-batches {current} ({best_time:.1f} ms)."]
        plan.meta = dict(base.meta)
        return plan
