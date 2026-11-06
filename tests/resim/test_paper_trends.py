"""Qualitative results from the paper's evaluation, checked on the demo's presets.

These pin down the shape of each claim (who wins, how the gap moves), including
the scenario where a baseline is expected to beat ResiHP.
"""

import pytest

from resim.methods.base import run_method
from resim.presets import SEVERITY, scenario_presets, timeline_presets
from resim.registry import DEFAULT_METHODS, METHODS
from resim.timeline import run_timeline

BASELINES = [m for m in DEFAULT_METHODS if m not in ("resihp", "fault_free")]


def preset(preset_id: str):
    return next(p for p in scenario_presets() if p["id"] == preset_id)["scenario"]


def run_all(scenario, names=DEFAULT_METHODS):
    return {name: run_method(METHODS[name], scenario) for name in names}


def throughput(result) -> float:
    return result.metrics.throughput if result.feasible else 0.0


def test_resihp_gap_widens_with_fail_slow_severity():
    """§8.3: weak, medium and severe fail-slow; baselines degrade, ResiHP holds."""
    gaps, kept = [], []
    for slowdown in (SEVERITY["weak"], SEVERITY["medium"], SEVERITY["severe"]):
        scenario = preset("fail-slow-medium").model_copy(deep=True)
        for fault in scenario.failures.gpus:
            fault.slowdown = slowdown
        results = run_all(scenario, ["resihp", "greyhound", "no_mitigation", "fault_free"])
        assert all(r.valid for r in results.values())
        gaps.append(throughput(results["resihp"]) / throughput(results["greyhound"]))
        kept.append(throughput(results["resihp"]) / throughput(results["fault_free"]))
    assert gaps[0] > 1.0
    assert gaps[0] < gaps[1] <= gaps[2]
    assert min(kept) > 0.9


def test_fail_stop_inside_a_tp_group_keeps_the_surviving_gpus():
    """§6.1: baselines drop the whole TP group; ResiHP keeps a power-of-two subgroup."""
    results = run_all(preset("fail-stop-tp"))
    ours = results["resihp"]
    assert ours.valid
    for name in BASELINES:
        other = results[name]
        assert throughput(ours) > throughput(other), name
        if other.feasible:
            assert ours.metrics.gpus_used > other.metrics.gpus_used, name


def test_only_resihp_survives_a_node_crash_hitting_every_replica_of_a_stage():
    """With (TP, DP) = (4, 2) both replicas of a stage share a node."""
    results = run_all(preset("node-crash"))
    assert results["resihp"].valid
    assert all(not results[name].feasible for name in BASELINES)


def test_adaptra_wins_its_home_scenario():
    """A congested inter-stage link under blocking P2P is what Adaptra's decoupled
    data plane targets; ResiHP has no counterpart, so Adaptra should come out ahead."""
    results = run_all(preset("slow-link"))
    adaptra = throughput(results["adaptra"])
    assert results["adaptra"].valid
    assert adaptra > throughput(results["resihp"])
    assert adaptra == max(throughput(results[name]) for name in BASELINES + ["resihp"])


@pytest.mark.parametrize("trace_id", ["frequent-crashes"])
def test_only_resihp_finishes_the_frequent_crash_trace(trace_id):
    """Table 6: workers fail repeatedly without recovery; the baselines abort."""
    request = next(p for p in timeline_presets() if p["id"] == trace_id)["request"]
    results = run_timeline(request)
    assert results["resihp"].aborted_at is None
    assert len(results["resihp"].points) == request.iterations
    assert all(results[name].aborted_at is not None for name in BASELINES)
