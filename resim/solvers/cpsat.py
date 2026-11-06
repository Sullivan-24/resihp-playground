"""OR-Tools CP-SAT backend: interval variables, per-worker no-overlap and memory reservoirs."""

from __future__ import annotations

import math
import os
import time

from ..plan import Op
from .model import SchedulingProblem, SolveResult

MEMORY_UNIT = 1 << 20  # bytes per reservoir level unit
RELATIVE_GAP = 0.005  # stop once the incumbent is proven within 0.5% of optimal


def solve_cpsat(problem: SchedulingProblem, time_limit_s: float, memory_workers: set[int] | None = None) -> SolveResult:
    """Solve with activation-memory reservoirs on `memory_workers` only (None = all)."""
    from ortools.sat.python import cp_model

    horizon_ms = problem.horizon_ms()
    unit = max(0.01, horizon_ms / 2_000_000)

    def ticks(ms: float) -> int:
        return int(round(ms / unit))

    model = cp_model.CpModel()
    horizon = ticks(horizon_ms) + 1
    start: dict[Op, cp_model.IntVar] = {}
    end: dict[Op, cp_model.LinearExpr] = {}
    intervals: dict[Op, cp_model.IntervalVar] = {}
    for op in problem.ops:
        d = max(0, ticks(problem.duration[op]))
        occupied = max(d, ticks(problem.busy(op)))
        s = model.new_int_var(0, horizon, f"s_{op.kind}{op.mb}_{op.stage}")
        start[op] = s
        end[op] = s + d
        intervals[op] = model.new_fixed_size_interval_var(s, occupied, f"i_{op.kind}{op.mb}_{op.stage}")

    for pred, succ, lag in problem.precedences:
        model.add(start[succ] >= end[pred] + ticks(lag))

    for wid, ops in problem.by_worker.items():
        if len(ops) > 1:
            model.add_no_overlap([intervals[op] for op in ops])
        limit = problem.mem_limit[wid]
        constrained = memory_workers is None or wid in memory_workers
        if ops and constrained and limit != float("inf"):
            times, changes = [], []
            for op in ops:
                times.append(start[op] if problem.mem_at_start[op] else end[op])
                delta = problem.mem_delta[op] / MEMORY_UNIT
                # Round allocations up and releases down so the level never dips below zero.
                changes.append(int(delta) if delta < 0 else math.ceil(delta))
            model.add_reservoir_constraint(times, changes, 0, max(0, int(limit // MEMORY_UNIT)))

    period = model.new_int_var(0, horizon + ticks(max(problem.tail.values(), default=0.0)) + 1, "T")
    for wid, ops in problem.by_worker.items():
        if not ops:
            continue
        tail = ticks(problem.tail[wid])
        # Redundant load bound: a worker's ops plus its tail fit in one period.
        model.add(period >= sum(max(0, ticks(problem.duration[op])) for op in ops) + tail)
        last = model.new_int_var(0, horizon, f"last_{wid}")
        model.add_max_equality(last, [end[op] for op in ops])
        if problem.staggered:
            first = model.new_int_var(0, horizon, f"first_{wid}")
            model.add_min_equality(first, [start[op] for op in ops])
            model.add(period >= last - first + tail)
        else:
            model.add(period >= last + tail)
    model.minimize(period)

    if problem.hint_orders:
        hint = problem.times_from_orders(
            problem.hint_orders,
            lambda op: max(0, ticks(problem.duration[op])),
            ticks,
            lambda op: max(max(0, ticks(problem.duration[op])), ticks(problem.busy(op))),
        )
        if hint is not None:
            for op, t in hint.items():
                model.add_hint(start[op], int(t))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(0.05, time_limit_s)
    solver.parameters.num_workers = max(1, min(8, os.cpu_count() or 1))
    solver.parameters.relative_gap_limit = RELATIVE_GAP
    t0 = time.perf_counter()
    status = solver.solve(model)
    wall = time.perf_counter() - t0
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        name = "infeasible" if status == cp_model.INFEASIBLE else "timeout"
        return SolveResult(None, name, wall_s=wall, backend="cp-sat")

    starts = {op: solver.value(start[op]) * unit for op in problem.ops}
    orders = {wid: sorted(ops, key=lambda op: (solver.value(start[op]), op)) for wid, ops in problem.by_worker.items()}
    return SolveResult(
        orders=orders,
        status="optimal" if status == cp_model.OPTIMAL else "feasible",
        objective_ms=solver.objective_value * unit,
        bound_ms=solver.best_objective_bound * unit,
        wall_s=wall,
        backend="cp-sat",
        starts_ms=starts,
    )
