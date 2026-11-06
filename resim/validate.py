"""Plan validation: every result shown in the demo must pass these checks."""

from __future__ import annotations

from collections import Counter

from .cluster import Cluster
from .cost import CostModel
from .executor import Trace
from .plan import Plan


def validate(plan: Plan, trace: Trace, truth: Cluster, cost: CostModel, *, enforce_memory: bool) -> list[str]:
    issues: list[str] = []
    num_layers = cost.num_layers

    owner: dict = {}
    for worker in plan.workers.values():
        if not worker.gpus:
            issues.append(f"worker {worker.wid} has no GPUs")
        for gpu in worker.gpus:
            if not truth.alive(gpu):
                issues.append(f"worker {worker.wid} runs on failed GPU {gpu}")
            if gpu in owner:
                issues.append(f"GPU {gpu} is shared by workers {owner[gpu]} and {worker.wid}")
            owner[gpu] = worker.wid

    for pipeline, layers in plan.stage_layers.items():
        cursor = 0
        for start, end in layers:
            if start != cursor or end <= start:
                issues.append(f"pipeline {pipeline} has a non-contiguous layer partition {layers}")
                break
            cursor = end
        else:
            if cursor != num_layers:
                issues.append(f"pipeline {pipeline} covers {cursor} of {num_layers} layers")

    for mb, route in plan.routes.items():
        expected = plan.stage_layers[plan.mb_pipeline[mb]]
        if len(route) != len(expected):
            issues.append(f"micro-batch {mb} visits {len(route)} stages, expected {len(expected)}")
            continue
        for stage, wid in enumerate(route):
            if plan.workers[wid].layers != expected[stage]:
                issues.append(f"micro-batch {mb} stage {stage} runs on worker {wid} without its layers")

    scheduled: Counter = Counter()
    for wid, ops in plan.orders.items():
        for op in ops:
            scheduled[op] += 1
            if plan.worker_of(op) != wid:
                issues.append(f"{op} is ordered on worker {wid} but routed to {plan.worker_of(op)}")
    duplicates = [op for op, n in scheduled.items() if n > 1]
    if duplicates:
        issues.append(f"{len(duplicates)} ops are scheduled more than once (e.g. {duplicates[0]})")
    missing = plan.num_ops() - len(scheduled)
    if missing > 0:
        issues.append(f"{missing} ops are never scheduled")

    if trace.deadlock:
        issues.append(f"execution deadlocks with {trace.unscheduled} ops unscheduled")

    if enforce_memory:
        capacity = cost.capacity_bytes()
        for wid, peak in trace.peak_bytes.items():
            if wid in plan.delegated_workers:
                # Activations may spill to host memory; model states must still fit.
                peak = trace.static_bytes[wid]
            if peak > capacity * (1 + 1e-9):
                issues.append(
                    f"worker {wid} exceeds memory: {peak / 1e9:.1f} GB > {capacity / 1e9:.1f} GB"
                )
    return issues
