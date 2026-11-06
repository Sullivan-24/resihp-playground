"""Oobleck (Jang et al., SOSP'23): resilience through pipeline templates.

Ported from the `sosp23-artifact` branch of SymbioticLab/Oobleck:
* Templates (§4.1, csrc/planning/pipeline_template.cpp): divide and conquer over
  (stages, layer range) minimizing t1 + t2 + t3, where t1 is warm-up, t2 is the
  steady state at the bottleneck stage k* ((2S + k* + 1) micro-batches) and t3 the
  cool-down (execution_result.h). A stage runs on one unit; here a unit is a TP
  group (or the node holding it), since the job's TP degree is fixed.
* Reconfiguration (§4.3, execution/engine.py on_reconfigure): drop lost units,
  move each pipeline to the template of its new size, borrow units from the
  biggest pipeline below the minimum size, merge pipelines if needed, copy missing
  layers from surviving replicas, and abort when a layer has no replica left.
* Batch distribution (§4.2.2): integer micro-batches per template minimizing the
  slowest pipeline, keeping the global batch.
Vanilla Oobleck does not detect fail-slow; Strengthened Oobleck feeds measured
(slowed) stage latencies into the batch distribution (Greyhound S2).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from ..cluster import Cluster, GroupId
from ..plan import Plan
from .base import (
    Context,
    Method,
    PipelineLayout,
    assign_microbatches,
    base_split,
    build_plan,
    counts_to_partition,
    static_orders,
)


@dataclass(frozen=True)
class Template:
    num_stages: int
    counts: tuple[int, ...]
    stage_latency: tuple[float, ...]
    t1: float
    t2: float
    t3: float
    kstar: int

    @property
    def iteration_time(self) -> float:
        return self.t1 + self.t2 + self.t3

    @property
    def kstar_latency(self) -> float:
        return self.stage_latency[self.kstar]

    def latency(self, microbatches: int) -> float:
        """Iteration time at a given batch: the bottleneck stage absorbs every extra micro-batch."""
        if microbatches == 0:
            return 0.0
        base = 2 * self.num_stages + self.kstar + 1
        return self.iteration_time + (microbatches - base) * self.kstar_latency


def _combine(left: tuple, right: tuple, split: tuple) -> tuple:
    """execution_result.h combine: node = (t, t1, t2, t3, kstar, kstar_latency, num_stages, split)."""
    _, l1, _, l3, lk, llat, ln, _ = left
    _, r1, _, r3, rk, rlat, rn, _ = right
    n = ln + rn
    if llat > rlat:
        kstar, klat, t3 = lk, llat, l3 + r1
    else:
        kstar, klat, t3 = rk + ln, rlat, r3
    t1 = l1 + r1
    t2 = (2 * n + kstar + 1) * klat
    return (t1 + t2 + t3, t1, t2, t3, kstar, klat, n, split)


def _leaf(lat: float) -> tuple:
    return (4 * lat, lat, 2 * lat, lat, 0, lat, 1, None)


def generate_templates(latencies: list[float], max_stages: int, *, force_general: bool = False) -> dict[int, Template]:
    """Oobleck's divide and conquer for every stage count up to max_stages.

    `latencies` are per-layer forward+backward times (the LM head folded into the
    last layer). When all transformer layers cost the same, subproblems depend only
    on (stages, layer count, holds the head), which keeps the search fast.
    """
    num_layers = len(latencies)
    prefix = [0.0]
    for x in latencies:
        prefix.append(prefix[-1] + x)
    uniform = not force_general and all(abs(x - latencies[0]) <= 1e-12 * max(1.0, latencies[0]) for x in latencies[:-1])

    if uniform:
        layer_lat = latencies[0]
        head_lat = latencies[-1] - layer_lat

        @lru_cache(maxsize=None)
        def dc_uniform(stages: int, layers: int, has_head: bool):
            if stages > layers:
                return None
            if stages == 1:
                return _leaf(layers * layer_lat + (head_lat if has_head else 0.0))
            best = None
            for k in range(1, layers):
                for s_left in range(1, stages):
                    left = dc_uniform(s_left, k, False)
                    right = dc_uniform(stages - s_left, layers - k, has_head)
                    if left is None or right is None:
                        continue
                    node = _combine(left, right, (k, s_left))
                    if best is None or node[0] < best[0] - 1e-12:
                        best = node
            return best

        def solve(stages: int, start: int, end: int):
            return dc_uniform(stages, end - start, end == num_layers)
    else:
        @lru_cache(maxsize=None)
        def solve(stages: int, start: int, end: int):
            if stages > end - start:
                return None
            if stages == 1:
                return _leaf(prefix[end] - prefix[start])
            best = None
            for k in range(start + 1, end):
                for s_left in range(1, stages):
                    left = solve(s_left, start, k)
                    right = solve(stages - s_left, k, end)
                    if left is None or right is None:
                        continue
                    node = _combine(left, right, (k - start, s_left))
                    if best is None or node[0] < best[0] - 1e-12:
                        best = node
            return best

    def counts_of(stages: int, start: int, end: int) -> list[int]:
        node = solve(stages, start, end)
        if node[7] is None:
            return [end - start]
        k, s_left = node[7]
        return counts_of(s_left, start, start + k) + counts_of(stages - s_left, start + k, end)

    templates: dict[int, Template] = {}
    for stages in range(1, max_stages + 1):
        node = solve(stages, 0, num_layers)
        if node is None:
            continue
        counts = counts_of(stages, 0, num_layers)
        bounds = counts_to_partition(counts)
        lat = tuple(prefix[e] - prefix[s] for s, e in bounds)
        templates[stages] = Template(stages, tuple(counts), lat, node[1], node[2], node[3], node[4])
    return templates


def distribute_batch(templates: list[Template], instances: list[int], total: int) -> list[int] | None:
    """Exact min-max of template latency with sum(instances[t] * B_t) == total."""
    inf = float("inf")
    best = {0: (0.0, [])}
    for template, count in zip(templates, instances):
        nxt: dict[int, tuple[float, list[int]]] = {}
        for reached, (worst, picks) in best.items():
            for b in range(0, (total - reached) // count + 1):
                s = reached + b * count
                value = max(worst, template.latency(b))
                if value < nxt.get(s, (inf, None))[0] - 1e-12:
                    nxt[s] = (value, picks + [b])
        best = nxt
    hit = best.get(total)
    return hit[1] if hit else None


def _biggest(pipelines: list[list[GroupId]], min_units: int) -> list[GroupId] | None:
    """engine.py _find_biggest_pipeline: the largest pipeline (last on ties) if it can yield a unit."""
    biggest = None
    for units in pipelines:
        if biggest is None or len(units) >= len(biggest):
            biggest = units
    return biggest if biggest is not None and len(biggest) > min_units else None


def reconfigure(pipelines: list[list[GroupId]], dead: set[GroupId], min_units: int) -> list[list[GroupId]]:
    """engine.py on_reconfigure: drop lost units, borrow from the biggest pipeline, merge."""
    alive = [[u for u in units if u not in dead] for units in pipelines]
    need_merge = False
    result: list[list[GroupId]] = []
    for units in alive:
        if not units:
            continue
        if len(units) >= min_units:
            result.append(units)
            continue
        while len(units) < min_units:
            biggest = _biggest(alive, min_units)
            if biggest is None:
                need_merge = True
                break
            while len(biggest) > min_units and len(units) < min_units:
                units.append(biggest.pop())
        result.append(units)
    result = [units for units in result if units]
    if need_merge:
        short = [u for u in result if len(u) < min_units]
        result = [u for u in result if len(u) >= min_units]
        while short:
            merged = short.pop(0)
            while len(merged) < min_units and short:
                merged.extend(short.pop(0))
            if len(merged) < min_units:
                if not result:
                    raise RuntimeError("ranks are insufficient")
                merged.extend(result.pop(0))
            result.append(merged)
    return result


class Oobleck(Method):
    name = "oobleck"
    label = "Oobleck"
    summary = (
        "Precomputed pipeline templates: a pipeline that loses a unit switches to the "
        "template with fewer units, borrowing or merging pipelines, and the global batch "
        "is redistributed across the heterogeneous pipelines."
    )
    knowledge = "fail-stop only (fail-slow is not detected)"
    knows_slow = False

    def plan(self, ctx: Context) -> Plan:
        p = ctx.scenario.parallel
        cost = ctx.cost
        L = ctx.scenario.model.num_layers
        layer_latency = cost.layer_times(p.tp).total
        latencies = [layer_latency] * L
        latencies[-1] += cost.head_times(p.tp).total
        templates = generate_templates(latencies, p.pp)

        def fits(t: Template) -> bool:
            layers = counts_to_partition(t.counts)
            for i, rng in enumerate(layers):
                need = cost.static_bytes(rng, p.tp, p.dp) + cost.activation_bytes(rng, p.tp) * (t.num_stages - i)
                if need > cost.capacity_bytes():
                    return False
            return True

        feasible_sizes = [n for n, t in templates.items() if fits(t)]
        if not feasible_sizes:
            return Plan.infeasible(self.name, "no pipeline template fits in GPU memory")
        min_units = min(feasible_sizes)

        dead = ctx.truth.dead_groups(ctx.scenario.options.failure_unit)
        initial = templates[p.pp]
        old_layers = counts_to_partition(initial.counts)
        for s, rng in enumerate(old_layers):
            if all((d, s) in dead for d in range(p.dp)):
                return Plan.infeasible(
                    self.name, f"no alive replica holds layers {rng[0]}-{rng[1] - 1}; Oobleck cannot recover"
                )
        pipelines = [[(d, s) for s in range(p.pp)] for d in range(p.dp)]
        try:
            pipelines = reconfigure(pipelines, dead, min_units) if dead else pipelines
        except RuntimeError as exc:
            return Plan.infeasible(self.name, f"reconfiguration failed: {exc}")
        if not pipelines:
            return Plan.infeasible(self.name, "no units left")

        view = ctx.belief(knows_slow=self.knows_slow, knows_links=self.knows_slow)
        groups = self.batch_groups(templates, view, pipelines)
        counts = distribute_batch([t for t, _ in groups], [len(members) for _, members in groups],
                                  p.global_microbatches)
        if counts is None:
            return Plan.infeasible(self.name, "no batch distribution matches the global batch")
        per_pipeline = [0] * len(pipelines)
        for (_, members), b in zip(groups, counts):
            for i in members:
                per_pipeline[i] = b
        sizes = sorted({len(u) for u in pipelines})
        mbs = assign_microbatches(per_pipeline)
        layouts = [
            PipelineLayout(
                pipeline=i,
                stage_gpus=[tuple(ctx.truth.group(*unit)) for unit in units],
                layers=counts_to_partition(templates[len(units)].counts),
                mbs=mbs[i],
            )
            for i, units in enumerate(pipelines)
            if per_pipeline[i] > 0
        ]
        plan = build_plan(self.name, layouts, split=base_split(ctx))
        static_orders(plan, p.schedule)
        plan.decisions.append(f"Templates: {', '.join(f'{n} units -> {list(templates[n].counts)}' for n in sizes)}.")
        if dead:
            plan.decisions.append(
                f"Reconfigure: {p.dp}x{p.pp} -> pipelines of {[len(u) for u in pipelines]} units "
                f"(min template {min_units})."
            )
        plan.decisions.append(f"Batch distribution: {per_pipeline} micro-batches per pipeline.")
        return plan

    def batch_groups(self, templates: dict[int, Template], view: Cluster,
                     pipelines: list[list[GroupId]]) -> list[tuple[Template, list[int]]]:
        """Vanilla Oobleck: one batch size per template, from profiled latencies."""
        groups: dict[int, list[int]] = {}
        for i, units in enumerate(pipelines):
            groups.setdefault(len(units), []).append(i)
        return [(templates[n], members) for n, members in sorted(groups.items())]


def slowed_template(template: Template, view: Cluster, units: list[GroupId]) -> Template:
    lat = tuple(
        template.stage_latency[i] * max(view.slowdown(g) for g in view.group(*unit)) for i, unit in enumerate(units)
    )
    kstar = 0
    for i in range(1, len(lat)):
        if lat[i] >= lat[kstar]:
            kstar = i
    n = template.num_stages
    return Template(n, template.counts, lat, sum(lat), (2 * n + kstar + 1) * lat[kstar], sum(lat[kstar:]), kstar)


class StrengthenedOobleck(Oobleck):
    name = "oobleck_plus"
    label = "Oobleck + Greyhound"
    summary = "Oobleck with Greyhound's fail-slow mitigation: measured (slowed) pipeline latencies drive the batch distribution."
    knowledge = "fail-stop and fail-slow"
    knows_slow = True

    def batch_groups(self, templates: dict[int, Template], view: Cluster,
                     pipelines: list[list[GroupId]]) -> list[tuple[Template, list[int]]]:
        return [(slowed_template(templates[len(units)], view, units), [i]) for i, units in enumerate(pipelines)]
