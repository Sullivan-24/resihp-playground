"""Compact JSON payloads for the web frontend."""

from __future__ import annotations

from resim.cluster import Cluster
from resim.methods.base import Method, MethodResult
from resim.plan import F, W
from resim.spec import Scenario
from resim.timeline import TimelineResult

KIND_INDEX = {F: 0, "B": 1, W: 2}
MAX_MEMORY_POINTS = 240


def _downsample(curve: list[tuple[float, float]]) -> list[list[float]]:
    if len(curve) <= MAX_MEMORY_POINTS:
        return [[round(t, 3), round(b / 1e9, 3)] for t, b in curve]
    step = len(curve) / MAX_MEMORY_POINTS
    picked, i = [], 0.0
    while int(i) < len(curve):
        window = curve[int(i): int(i + step) or int(i) + 1]
        t, b = max(window, key=lambda x: x[1])
        picked.append([round(t, 3), round(b / 1e9, 3)])
        i += step
    picked.append([round(curve[-1][0], 3), round(curve[-1][1] / 1e9, 3)])
    return picked


def method_payload(method: Method, result: MethodResult, scenario: Scenario) -> dict:
    plan = result.plan
    payload: dict = {
        "method": method.name,
        "label": method.label,
        "summary": method.summary,
        "knowledge": method.knowledge,
        "feasible": result.feasible,
        "valid": result.valid,
        "reason": plan.reason,
        "issues": result.issues,
        "solveMs": round(result.solve_ms, 2),
        "decisions": plan.decisions,
        "solver": plan.meta.get("solver"),
        "metrics": result.metrics.as_dict() if result.metrics else None,
    }
    if not result.feasible or result.trace is None:
        return payload
    trace = result.trace
    workers = []
    for wid, w in sorted(plan.workers.items()):
        workers.append({
            "id": wid,
            "pipeline": w.pipeline,
            "stage": w.stage,
            "layers": list(w.layers),
            "gpus": [list(g) for g in w.gpus],
            "tp": w.tp,
            "delegated": wid in plan.delegated_workers,
            "busyMs": round(trace.busy.get(wid, 0.0), 3),
            "peakGb": round(trace.peak_bytes.get(wid, 0.0) / 1e9, 3),
            "staticGb": round(trace.static_bytes.get(wid, 0.0) / 1e9, 3),
        })
    ops = []
    for wid, order in plan.orders.items():
        for op in order:
            if op in trace.start:
                ops.append([wid, KIND_INDEX[op.kind], op.mb, op.stage, round(trace.start[op], 3), round(trace.end[op], 3)])
    ops.sort(key=lambda o: (o[0], o[4]))
    used = {tuple(g) for w in plan.workers.values() for g in w.gpus}
    truth = Cluster(scenario)
    standby = [list(g) for g in truth.gpus() if truth.alive(g) and g not in used]
    payload.update({
        "workers": workers,
        "ops": ops,
        "mbPipeline": [plan.mb_pipeline[mb] for mb in sorted(plan.mb_pipeline)],
        "memory": {str(wid): _downsample(curve) for wid, curve in trace.memory.items()},
        "makespan": round(trace.makespan, 3),
        "standbyGpus": standby,
        "migrations": [list(m) for m in plan.meta.get("migrations", [])],
        "warmup": plan.meta.get("warmup"),
        "partition": plan.meta.get("partition"),
    })
    return payload


def timeline_payload(result: TimelineResult) -> dict:
    return {
        "method": result.method,
        "label": result.label,
        "points": [[p.iteration, round(p.time_s, 3), round(p.throughput, 4), p.samples] for p in result.points],
        "notes": [[round(t, 3), text] for t, text in result.notes],
        "abortedAt": result.aborted_at,
        "averageThroughput": round(result.average_throughput, 4),
        "totalTimeS": round(result.total_time_s, 3),
        "totalSamples": result.total_samples,
    }
