"""Greyhound S2/S3 and ReCycle normalization, rerouting and MILP."""

from __future__ import annotations

import itertools

import pytest
from conftest import llama13b, toy

from resim import FailureSpec, GpuFault
from resim.methods.base import run_method
from resim.methods.greyhound import Greyhound, GreyhoundOracle, consolidate_stragglers, minmax_allocation
from resim.methods.recycle import ReCycle, assign_roles, normalize_failures


@pytest.mark.parametrize("times,total", [([1.0, 2.0], 16), ([1.0, 1.5, 3.0], 17), ([2.0, 2.0, 2.0, 7.0], 23)])
def test_minmax_allocation_is_optimal(times, total):
    got = minmax_allocation(total, times)
    assert sum(got) == total
    best = min(
        max(c * t for c, t in zip(counts, times))
        for counts in itertools.product(range(1, total + 1), repeat=len(times))
        if sum(counts) == total
    )
    assert max(c * t for c, t in zip(got, times)) == pytest.approx(best)


def test_greyhound_redistributes_away_from_slow_replica():
    slow = FailureSpec(gpus=[GpuFault(dp=1, pp=2, tp=0, kind="slow", slowdown=2.0)])
    result = run_method(Greyhound(), llama13b(slow))
    assert result.plan.meta["level"] == "S2"
    counts = {}
    for mb, d in result.plan.mb_pipeline.items():
        counts[d] = counts.get(d, 0) + 1
    assert counts[0] > counts[1]
    oracle = run_method(GreyhoundOracle(), llama13b(slow))
    assert oracle.metrics.throughput >= result.metrics.throughput - 1e-9


def test_straggler_consolidation_packs_slow_gpus():
    scenario = llama13b(FailureSpec(gpus=[
        GpuFault(dp=0, pp=1, tp=0, kind="slow", slowdown=2.0),
        GpuFault(dp=1, pp=2, tp=3, kind="slow", slowdown=2.0),
    ]))
    from resim.cluster import Cluster

    view = Cluster(scenario)
    groups = {d: [tuple(view.group(d, s)) for s in range(4)] for d in range(2)}
    merged = consolidate_stragglers(view, groups)
    holders = [(d, s) for d, stages in merged.items() for s, gpus in enumerate(stages)
               if any(view.slowdown(g) > 1 for g in gpus)]
    assert len(holders) == 1


def test_normalization_spreads_failures_to_late_stages():
    assert normalize_failures(1, dp=3, pp=4, microbatches=8) == [0, 0, 0, 1]
    assert normalize_failures(2, dp=3, pp=4, microbatches=8) == [0, 0, 1, 1]
    assert normalize_failures(3, dp=2, pp=2, microbatches=8) is None


def test_role_swap_moves_failure_to_target_stage():
    roles = assign_roles({(1, 0)}, dp=2, pp=4, targets=[0, 0, 0, 1])
    assert roles[(1, 3)] == (1, 0)
    assert roles[(1, 0)] == (1, 3)


def test_recycle_reroutes_round_robin_and_validates():
    scenario = toy(pp=4, dp=3, mbs=8, gpus=[GpuFault(dp=1, pp=2, tp=0, kind="stop")])
    result = run_method(ReCycle(), scenario)
    assert not result.issues
    assert result.metrics.migrations == 8
    peers = {result.plan.workers[route[3]].pipeline for mb, route in result.plan.routes.items()
             if result.plan.mb_pipeline[mb] == 1}
    assert peers == {0, 2}
    assert result.plan.meta["solver"]["status"] in {"optimal", "feasible"}


def test_recycle_aborts_without_functional_peer():
    dead = FailureSpec(gpus=[GpuFault(dp=d, pp=0, tp=0, kind="stop") for d in range(2)])
    result = run_method(ReCycle(), llama13b(dead))
    assert not result.feasible


def test_recycle_milp_objective_matches_replay():
    result = run_method(ReCycle(), toy(pp=4, dp=2, mbs=6, gpus=[GpuFault(dp=0, pp=1, tp=0, kind="stop")]))
    solver = result.plan.meta["solver"]
    assert solver["objective_ms"] == pytest.approx(result.metrics.iteration_ms, rel=1e-3)
