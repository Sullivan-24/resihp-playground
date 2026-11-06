"""Pluggable solvers for ReCycle's schedule MILP."""

from __future__ import annotations

from .cpsat import solve_cpsat
from .gurobi import gurobi_available, solve_gurobi
from .model import SchedulingProblem, SolveResult, build_problem


def solve(problem: SchedulingProblem, backend: str, time_limit_s: float) -> SolveResult:
    if backend == "gurobi" and gurobi_available():
        return solve_gurobi(problem, time_limit_s)
    result = solve_cpsat(problem, time_limit_s)
    if backend == "gurobi":
        result.notes.append("gurobipy unavailable; solved with CP-SAT instead")
    return result


__all__ = ["SchedulingProblem", "SolveResult", "build_problem", "solve", "solve_cpsat", "solve_gurobi"]
