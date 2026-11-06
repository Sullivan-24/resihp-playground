"""Gurobi backend following ReCycle's MILP literally (Eqs. 1-6).

Per-worker ordering binaries O[o, o'] give no-overlap via indicator constraints
(Eq. 5) and the activation memory seen by each op (Eq. 6). Used offline to
precompute presets; requires a Gurobi license (the pip license is size-limited).
"""

from __future__ import annotations

import time
from itertools import combinations

from ..plan import Op
from .model import SchedulingProblem, SolveResult


def gurobi_available() -> bool:
    try:
        import gurobipy  # noqa: F401
    except ImportError:
        return False
    return True


def solve_gurobi(problem: SchedulingProblem, time_limit_s: float, memory_workers: set[int] | None = None) -> SolveResult:
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except ImportError:
        return SolveResult(None, "unavailable", backend="gurobi", notes=["gurobipy is not installed"])

    t0 = time.perf_counter()
    model = gp.Model("recycle")
    model.Params.OutputFlag = 0
    model.Params.TimeLimit = time_limit_s
    horizon = problem.horizon_ms()

    start = {op: model.addVar(lb=0.0, ub=horizon, name=f"s_{op.kind}{op.mb}_{op.stage}") for op in problem.ops}
    end = {op: start[op] + problem.duration[op] for op in problem.ops}
    for pred, succ, lag in problem.precedences:
        model.addConstr(start[succ] >= end[pred] + lag)

    after: dict[tuple[Op, Op], gp.Var] = {}
    for ops in problem.by_worker.values():
        for a, b in combinations(ops, 2):
            o = model.addVar(vtype=GRB.BINARY)
            after[(a, b)] = o  # 1 if b runs after a
            model.addGenConstrIndicator(o, True, start[b] >= start[a] + problem.busy(a))
            model.addGenConstrIndicator(o, False, start[a] >= start[b] + problem.busy(b))

    def runs_before(a: Op, b: Op):
        return after[(a, b)] if (a, b) in after else 1 - after[(b, a)]

    for wid, ops in problem.by_worker.items():
        limit = problem.mem_limit[wid]
        if limit == float("inf") or (memory_workers is not None and wid not in memory_workers):
            continue
        for b in ops:
            if not problem.mem_at_start[b]:
                continue
            model.addConstr(
                problem.mem_delta[b] + gp.quicksum(problem.mem_delta[a] * runs_before(a, b) for a in ops if a != b)
                <= limit
            )

    period = model.addVar(lb=0.0, name="T")
    for wid, ops in problem.by_worker.items():
        if not ops:
            continue
        if problem.staggered:
            first = model.addVar(lb=0.0, ub=horizon)
            for op in ops:
                model.addConstr(first <= start[op])
            for op in ops:
                model.addConstr(period >= end[op] - first + problem.tail[wid])
        else:
            for op in ops:
                model.addConstr(period >= end[op] + problem.tail[wid])
    model.setObjective(period, GRB.MINIMIZE)

    if problem.hint_orders:
        hint = problem.times_from_orders(problem.hint_orders, problem.duration.__getitem__, float, problem.busy)
        if hint is not None:
            for op, t in hint.items():
                start[op].Start = t
    model.optimize()
    wall = time.perf_counter() - t0
    if model.SolCount == 0:
        status = "infeasible" if model.Status == GRB.INFEASIBLE else "timeout"
        return SolveResult(None, status, wall_s=wall, backend="gurobi")
    orders = {wid: sorted(ops, key=lambda op: (start[op].X, op)) for wid, ops in problem.by_worker.items()}
    return SolveResult(
        orders=orders,
        status="optimal" if model.Status == GRB.OPTIMAL else "feasible",
        objective_ms=model.ObjVal,
        bound_ms=model.ObjBound,
        wall_s=wall,
        backend="gurobi",
        starts_ms={op: start[op].X for op in problem.ops},
    )
