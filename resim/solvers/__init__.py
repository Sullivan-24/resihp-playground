"""Pluggable solvers for ReCycle's schedule MILP."""

from __future__ import annotations

import time

from .cpsat import solve_cpsat
from .gurobi import gurobi_available, solve_gurobi
from .model import SchedulingProblem, SolveResult, build_problem


def solve(problem: SchedulingProblem, backend: str, time_limit_s: float) -> SolveResult:
    """Solve with lazily generated memory constraints.

    Memory reservoirs are expensive and rarely binding, so the model is first solved
    without them; reservoirs are then added only for workers whose memory the
    solution violates. A relaxed optimum that respects memory is optimal for the
    full model, so this is exact.
    """
    use_gurobi = backend == "gurobi" and gurobi_available()
    solver = solve_gurobi if use_gurobi else solve_cpsat
    deadline = time.perf_counter() + time_limit_s
    constrained: set[int] = set()
    rounds = 0
    total_wall = 0.0
    while True:
        rounds += 1
        remaining = max(0.05, deadline - time.perf_counter())
        result = solver(problem, remaining, constrained)
        total_wall += result.wall_s
        if result.orders is None:
            break
        violators = problem.memory_violations(result.starts_ms)
        if not violators:
            break
        constrained |= violators
        if time.perf_counter() >= deadline:
            result = SolveResult(None, "timeout", wall_s=total_wall, backend=result.backend,
                                 notes=["memory constraints were still violated when time ran out"])
            break
    result.wall_s = total_wall
    if rounds > 1:
        result.notes.append(f"memory constraints added for {len(constrained)} worker(s) over {rounds} rounds")
    if backend == "gurobi" and not use_gurobi:
        result.notes.append("gurobipy unavailable; solved with CP-SAT instead")
    return result


__all__ = ["SchedulingProblem", "SolveResult", "build_problem", "solve", "solve_cpsat", "solve_gurobi"]
