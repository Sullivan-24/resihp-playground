"""Iteration-level metrics derived from a replayed trace."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass

from .cluster import Cluster
from .cost import CostModel
from .executor import Trace, replica_counts
from .plan import Plan
from .spec import Scenario


@dataclass
class Metrics:
    iteration_ms: float
    compute_ms: float
    sync_ms: float
    throughput: float
    tokens_per_s: float
    bubble_ratio: float
    peak_memory_gb: float
    capacity_gb: float
    migrations: int
    workers: int
    gpus_used: int
    gpus_total: int

    def as_dict(self) -> dict:
        return asdict(self)


def worker_tails(plan: Plan, cost: CostModel, cluster: Cluster) -> dict[int, float]:
    """Gradient all-reduce plus optimizer step each worker runs after its last op."""
    replicas = replica_counts(plan)
    nodes_by_layers: dict[tuple[int, int], set[int]] = defaultdict(set)
    for w in plan.workers.values():
        nodes_by_layers[w.layers].update(cluster.node(g) for g in w.gpus)
    tails: dict[int, float] = {}
    for wid, w in plan.workers.items():
        n = replicas[w.layers]
        same_node = len(nodes_by_layers[w.layers]) == 1
        tails[wid] = cost.sync_ms(w.layers, w.tp, n, same_node) + cost.optimizer_ms(w.layers, w.tp, n)
    return tails


def compute_metrics(plan: Plan, trace: Trace, scenario: Scenario, cost: CostModel, truth: Cluster) -> Metrics:
    active = [wid for wid in plan.workers if wid in trace.busy]
    tails = worker_tails(plan, cost, truth) if scenario.options.include_sync else {}
    if plan.staggered_optimizer:
        iteration = max(trace.last[w] - trace.first[w] + tails.get(w, 0.0) for w in active)
    else:
        iteration = trace.makespan + max((tails.get(w, 0.0) for w in active), default=0.0)
    sync = iteration - trace.makespan
    samples = len(plan.routes) * scenario.model.micro_batch_size
    seconds = iteration / 1e3
    busy = sum(trace.busy[w] for w in active)
    bubble = 1.0 - busy / (len(active) * trace.makespan) if active and trace.makespan > 0 else 0.0
    return Metrics(
        iteration_ms=iteration,
        compute_ms=trace.makespan,
        sync_ms=sync,
        throughput=samples / seconds if seconds > 0 else 0.0,
        tokens_per_s=samples * scenario.model.seq_len / seconds if seconds > 0 else 0.0,
        bubble_ratio=bubble,
        peak_memory_gb=max(trace.peak_bytes.values(), default=0.0) / 1e9,
        capacity_gb=cost.capacity_bytes() / 1e9,
        migrations=plan.migrated_ops(),
        workers=len(active),
        gpus_used=sum(plan.workers[w].tp for w in active),
        gpus_total=scenario.parallel.world_size,
    )
