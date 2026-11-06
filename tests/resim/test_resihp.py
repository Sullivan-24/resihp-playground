"""ResiHP: Eq. 3/4 subgroup selection, stage removal and Algorithm 1 migration."""

from __future__ import annotations

from conftest import llama13b

from resim import FailureSpec, GpuFault
from resim.methods.base import run_method
from resim.methods.recycle import ReCycle
from resim.methods.resihp import ResiHP, select_tp_subgroup
from resim.registry import METHODS


def test_eq4_prefers_aggregate_throughput():
    gpus = [(0, 0, i) for i in range(4)]
    healthy = {g: 1.0 for g in gpus}
    assert len(select_tp_subgroup(gpus, healthy, 1).gpus) == 4
    one_slow = {**healthy, gpus[0]: 0.2}
    choice = select_tp_subgroup(gpus, one_slow, 1)
    assert len(choice.gpus) == 2 and gpus[0] not in choice.gpus
    assert len(choice.standby) == 2
    three_left = gpus[1:]
    choice = select_tp_subgroup(three_left, healthy, 1)
    assert len(choice.gpus) == 2 and len(choice.standby) == 1
    assert select_tp_subgroup(three_left, healthy, 4) is None


def test_keeps_partial_tp_group_and_beats_exclusion():
    partial = run_method(ResiHP(), llama13b(FailureSpec(gpus=[GpuFault(dp=1, pp=2, tp=0, kind="stop")])))
    whole = run_method(ResiHP(), llama13b(FailureSpec(gpus=[GpuFault(dp=1, pp=2, tp=t, kind="stop") for t in range(4)])))
    assert not partial.issues and not whole.issues
    assert any(w.tp == 2 for w in partial.plan.workers.values())
    assert partial.metrics.throughput > whole.metrics.throughput


def test_survives_loss_of_every_replica_of_a_stage():
    dead = FailureSpec(gpus=[GpuFault(dp=d, pp=2, tp=t, kind="stop") for d in range(2) for t in range(4)])
    result = run_method(ResiHP(), llama13b(dead))
    assert not result.issues
    assert all(len(layers) == 3 for layers in result.plan.stage_layers.values())
    assert not run_method(ReCycle(), llama13b(dead)).feasible


def test_migration_moves_load_off_the_slow_replica_without_ping_pong():
    slow = FailureSpec(gpus=[GpuFault(dp=1, pp=2, tp=0, kind="slow", slowdown=2.0)])
    result = run_method(ResiHP(), llama13b(slow))
    moves = result.plan.meta["migrations"]
    stage2 = [(src, dst) for (_mb, stage, src, dst, _k) in moves if stage == 2]
    assert stage2
    pairs = {tuple(sorted(p)) for p in stage2}
    for a, b in pairs:
        forward = sum(1 for p in stage2 if p == (a, b))
        backward = sum(1 for p in stage2 if p == (b, a))
        assert min(forward, backward) <= 1


def test_beats_every_baseline_on_the_headline_scenarios():
    scenarios = [
        FailureSpec(gpus=[GpuFault(dp=1, pp=2, tp=0, kind="slow", slowdown=2.0)]),
        FailureSpec(gpus=[GpuFault(dp=1, pp=2, tp=0, kind="stop")]),
        FailureSpec(gpus=[GpuFault(dp=1, pp=2, tp=0, kind="stop"), GpuFault(dp=0, pp=1, tp=3, kind="slow", slowdown=2.0)]),
    ]
    for failures in scenarios:
        scenario = llama13b(failures)
        ours = run_method(METHODS["resihp"], scenario).metrics.throughput
        for name in ("greyhound", "recycle", "recycle_plus", "oobleck", "oobleck_plus", "adaptra", "no_mitigation"):
            other = run_method(METHODS[name], scenario)
            if other.metrics is not None:
                assert ours > other.metrics.throughput, (name, failures)
