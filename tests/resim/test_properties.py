"""Property-based checks: every plan of every method validates on random clusters."""

from __future__ import annotations

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from resim import FailureSpec, GpuFault, ModelSpec, Options, ParallelSpec, Scenario
from resim.registry import DEFAULT_METHODS, METHODS, run_method


@st.composite
def scenarios(draw):
    pp = draw(st.sampled_from([2, 4]))
    dp = draw(st.sampled_from([2, 3]))
    tp = draw(st.sampled_from([2, 4]))
    faults = []
    for _ in range(draw(st.integers(0, 3))):
        kind = draw(st.sampled_from(["slow", "stop"]))
        faults.append(GpuFault(
            dp=draw(st.integers(0, dp - 1)), pp=draw(st.integers(0, pp - 1)), tp=draw(st.integers(0, tp - 1)),
            kind=kind, slowdown=draw(st.sampled_from([1.5, 2.0, 3.0])) if kind == "slow" else 1.0,
        ))
    return Scenario(
        model=ModelSpec(name="LLaMA2-7B", num_layers=16, hidden_size=4096, ffn_hidden_size=11008,
                        num_heads=32, num_kv_heads=32, seq_len=2048),
        parallel=ParallelSpec(tp=tp, pp=pp, dp=dp, microbatches_per_replica=draw(st.sampled_from([4, 6, 8])),
                              schedule=draw(st.sampled_from(["1f1b", "zbh1"]))),
        failures=FailureSpec(gpus=faults),
        options=Options(solver_time_limit_s=0.5),
    )


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(scenarios())
def test_every_feasible_plan_is_valid(scenario):
    no_mitigation = run_method(METHODS["no_mitigation"], scenario)
    for name in DEFAULT_METHODS:
        result = run_method(METHODS[name], scenario)
        if not result.feasible:
            continue
        assert not result.issues, (name, result.issues)
        assert result.metrics.throughput > 0
    ours = run_method(METHODS["resihp"], scenario)
    assert ours.feasible, ours.plan.reason
    if no_mitigation.feasible:
        assert ours.metrics.throughput >= no_mitigation.metrics.throughput * 0.999
    healthy = run_method(METHODS["resihp"], scenario.healthy()).metrics.throughput
    assert ours.metrics.throughput <= healthy * 1.02
