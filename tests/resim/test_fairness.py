"""Fairness protocol: every system starts from the same healthy plan."""

import pytest

from resim.methods.base import run_method
from resim.presets import scenario_presets
from resim.registry import DEFAULT_METHODS, METHODS

PRESETS = [p for p in scenario_presets() if p["id"] != "xlarge"]


@pytest.mark.parametrize("preset", PRESETS, ids=lambda p: p["id"])
def test_every_method_matches_fault_free_on_a_healthy_cluster(preset):
    scenario = preset["scenario"].healthy()
    reference = run_method(METHODS["fault_free"], scenario)
    assert reference.valid
    for name in DEFAULT_METHODS:
        result = run_method(METHODS[name], scenario)
        assert result.valid, (name, result.issues)
        assert result.metrics.throughput == pytest.approx(reference.metrics.throughput, rel=1e-9), name


@pytest.mark.parametrize("preset", PRESETS, ids=lambda p: p["id"])
def test_fault_free_bounds_every_method_under_failures(preset):
    reference = run_method(METHODS["fault_free"], preset["scenario"]).metrics.throughput
    for name in DEFAULT_METHODS:
        result = run_method(METHODS[name], preset["scenario"])
        if result.feasible:
            assert result.metrics.throughput <= reference * (1 + 1e-9), name
