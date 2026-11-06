"""Method interface, shared plan builders and the evaluation pipeline."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field

from ..cluster import Cluster, GpuId
from ..cost import CostModel
from ..executor import TimingModel, Trace, replay
from ..metrics import Metrics, compute_metrics
from ..plan import Plan, Worker
from ..schedules import schedule_splits_backward, stage_order
from ..spec import Scenario
from ..validate import validate


@dataclass
class Context:
    scenario: Scenario
    cost: CostModel
    truth: Cluster

    @classmethod
    def build(cls, scenario: Scenario) -> Context:
        return cls(scenario, CostModel(scenario), Cluster(scenario))

    def belief(self, *, knows_slow: bool, knows_links: bool) -> Cluster:
        return self.truth.believed(knows_slow=knows_slow, knows_links=knows_links)

    @property
    def blocking(self) -> bool:
        return self.scenario.options.comm_semantics == "blocking"


@dataclass
class PipelineLayout:
    """One pipeline: the GPUs of each stage worker, its layer ranges and micro-batches."""

    pipeline: int
    stage_gpus: list[tuple[GpuId, ...]]
    layers: list[tuple[int, int]]
    mbs: list[int]


def uniform_partition(num_layers: int, num_stages: int) -> list[tuple[int, int]]:
    """Even split; the remainder goes to the earliest stages (the last holds the LM head)."""
    base, extra = divmod(num_layers, num_stages)
    bounds, start = [], 0
    for s in range(num_stages):
        size = base + (1 if s < extra else 0)
        bounds.append((start, start + size))
        start += size
    return bounds


def counts_to_partition(counts: Sequence[int]) -> list[tuple[int, int]]:
    bounds, start = [], 0
    for n in counts:
        bounds.append((start, start + n))
        start += n
    return bounds


def split_evenly(total: int, n: int) -> list[int]:
    base, extra = divmod(total, n)
    return [base + (1 if i < extra else 0) for i in range(n)]


def assign_microbatches(counts: Sequence[int]) -> list[list[int]]:
    out, nxt = [], 0
    for c in counts:
        out.append(list(range(nxt, nxt + c)))
        nxt += c
    return out


def build_plan(method: str, layouts: Sequence[PipelineLayout], split: bool) -> Plan:
    workers: dict[int, Worker] = {}
    routes: dict[int, list[int]] = {}
    mb_pipeline: dict[int, int] = {}
    stage_layers: dict[int, list[tuple[int, int]]] = {}
    for layout in layouts:
        stage_layers[layout.pipeline] = list(layout.layers)
        wids = []
        for stage, gpus in enumerate(layout.stage_gpus):
            wid = len(workers)
            workers[wid] = Worker(wid, tuple(gpus), layout.pipeline, stage, layout.layers[stage])
            wids.append(wid)
        for mb in layout.mbs:
            routes[mb] = list(wids)
            mb_pipeline[mb] = layout.pipeline
    return Plan(
        method=method,
        workers=workers,
        split_backward=split,
        mb_pipeline=mb_pipeline,
        routes=routes,
        stage_layers=stage_layers,
    )


def static_orders(plan: Plan, schedule: str) -> None:
    """Fill plan.orders with a standard schedule, pipeline by pipeline."""
    by_pipeline: dict[int, list[int]] = {}
    for mb in sorted(plan.routes):
        by_pipeline.setdefault(plan.mb_pipeline[mb], []).append(mb)
    orders: dict[int, list] = {wid: [] for wid in plan.workers}
    for pipeline, mbs in by_pipeline.items():
        route = plan.routes[mbs[0]]
        for stage, wid in enumerate(route):
            orders[wid] = stage_order(schedule, len(route), stage, mbs, plan.split_backward)
    plan.orders = orders


def surviving_replicas(ctx: Context) -> list[int]:
    dead = ctx.truth.dead_groups(ctx.scenario.options.failure_unit)
    return [d for d in range(ctx.scenario.parallel.dp) if all((d, s) not in dead for s in range(ctx.scenario.parallel.pp))]


def checkpoint_restart_layouts(ctx: Context, replicas: Sequence[int], counts: Sequence[int] | None = None,
                               layers: list[tuple[int, int]] | None = None) -> list[PipelineLayout]:
    """Megatron's default reaction to fail-stop: restart from the checkpoint on the
    replicas whose GPUs are all healthy, keeping the global batch."""
    p = ctx.scenario.parallel
    layers = layers or uniform_partition(ctx.scenario.model.num_layers, p.pp)
    if counts is None:
        counts = split_evenly(p.global_microbatches, len(replicas))
    mbs = assign_microbatches(counts)
    return [
        PipelineLayout(
            pipeline=d,
            stage_gpus=[tuple(ctx.truth.group(d, s)) for s in range(p.pp)],
            layers=list(layers),
            mbs=mbs[i],
        )
        for i, d in enumerate(replicas)
    ]


def base_split(ctx: Context) -> bool:
    return schedule_splits_backward(ctx.scenario.parallel.schedule)


class Method(ABC):
    name: str = ""
    label: str = ""
    summary: str = ""
    knowledge: str = ""
    healthy_truth: bool = False

    @abstractmethod
    def plan(self, ctx: Context) -> Plan: ...


@dataclass
class MethodResult:
    name: str
    label: str
    plan: Plan
    trace: Trace | None
    metrics: Metrics | None
    issues: list[str] = field(default_factory=list)
    solve_ms: float = 0.0

    @property
    def feasible(self) -> bool:
        return self.plan.feasible and self.metrics is not None

    @property
    def valid(self) -> bool:
        return self.feasible and not self.issues


def evaluate(plan: Plan, ctx: Context, truth: Cluster | None = None) -> tuple[Trace, Metrics, list[str]]:
    truth = truth or ctx.truth
    timing = TimingModel(plan, truth, ctx.cost, blocking=ctx.blocking)
    trace = replay(plan, timing, ctx.cost)
    issues = validate(plan, trace, truth, ctx.cost, enforce_memory=ctx.scenario.options.enforce_memory)
    metrics = compute_metrics(plan, trace, ctx.scenario, ctx.cost, truth)
    return trace, metrics, issues


def run_method(method: Method, scenario: Scenario) -> MethodResult:
    ctx = Context.build(scenario.healthy() if method.healthy_truth else scenario)
    t0 = time.perf_counter()
    plan = method.plan(ctx)
    solve_ms = (time.perf_counter() - t0) * 1e3
    if not plan.feasible:
        return MethodResult(method.name, method.label, plan, None, None, [plan.reason or "infeasible"], solve_ms)
    plan.staggered_optimizer = scenario.options.staggered_optimizer
    trace, metrics, issues = evaluate(plan, ctx)
    return MethodResult(method.name, method.label, plan, trace, metrics, issues, solve_ms)
