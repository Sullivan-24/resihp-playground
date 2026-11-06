"""Oobleck: the ported planner against its upstream unit tests and engine semantics."""

from __future__ import annotations

import itertools

from conftest import llama13b

from resim import FailureSpec, GpuFault
from resim.methods.base import counts_to_partition, run_method
from resim.methods.oobleck import Oobleck, distribute_batch, generate_templates, reconfigure


def partitions(latencies, max_stages):
    return {n: counts_to_partition(t.counts) for n, t in generate_templates(latencies, max_stages).items()}


def test_matches_upstream_divide_and_conquer_tests():
    # SymbioticLab/Oobleck develop: rust/pipeline_template_generator.rs tests.
    increasing = partitions([2.0 * (i + 1) for i in range(6)], 6)
    assert increasing[1] == [(0, 6)]
    assert increasing[2] == [(0, 4), (4, 6)]
    assert increasing[3] == [(0, 3), (3, 5), (5, 6)]
    assert increasing[4] == [(0, 3), (3, 4), (4, 5), (5, 6)]
    assert partitions([2.0] * 6, 2)[2] == [(0, 3), (3, 6)]


def test_uniform_fast_path_equals_general_search():
    uniform = [5.0] * 11 + [9.0]
    fast = generate_templates(uniform, 5)
    general = generate_templates(uniform, 5, force_general=True)
    for n in fast:
        assert fast[n].counts == general[n].counts


def test_every_template_covers_all_layers():
    for n, t in generate_templates([1.0] * 39 + [4.0], 8).items():
        assert sum(t.counts) == 40 and len(t.counts) == n and min(t.counts) >= 1


def test_reconfigure_borrows_from_biggest_and_merges():
    pipelines = [[(0, s) for s in range(4)], [(1, s) for s in range(4)], [(2, s) for s in range(4)]]
    dead = {(0, 0), (0, 1), (0, 2)}
    result = reconfigure([list(p) for p in pipelines], dead, min_units=3)
    # Pipeline 0 keeps one unit and borrows one from each of the other two pipelines.
    assert [len(p) for p in result] == [3, 3, 3]
    assert result[0][0] == (0, 3)
    merged = reconfigure([[(0, 0), (0, 1)], [(1, 0), (1, 1)]], {(0, 0), (1, 0)}, min_units=2)
    assert [len(p) for p in merged] == [2]


def test_batch_distribution_is_exact_min_max():
    temps = generate_templates([10.0] * 8, 4)
    types, instances = [temps[4], temps[3]], [1, 2]
    best = distribute_batch(types, instances, 20)
    assert best[0] * 1 + best[1] * 2 == 20
    brute = min(
        (max(types[0].latency(a), types[1].latency(b)), (a, b))
        for a, b in itertools.product(range(21), range(11))
        if a + 2 * b == 20
    )
    assert max(types[0].latency(best[0]), types[1].latency(best[1])) == brute[0]


def test_aborts_when_every_replica_of_a_layer_is_lost():
    dead = FailureSpec(gpus=[GpuFault(dp=d, pp=1, tp=0, kind="stop") for d in range(2)])
    result = run_method(Oobleck(), llama13b(dead))
    assert not result.feasible
    assert "no alive replica" in result.plan.reason


def test_shrinks_the_failed_pipeline():
    result = run_method(Oobleck(), llama13b(FailureSpec(gpus=[GpuFault(dp=1, pp=2, tp=0, kind="stop")])))
    assert not result.issues
    sizes = sorted(len(layers) for layers in result.plan.stage_layers.values())
    assert sizes == [3, 4]
