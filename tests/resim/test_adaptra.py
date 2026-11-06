"""Adaptra: Algorithms 1/2 and the paper's Fig. 4/5 numbers."""

from __future__ import annotations

import pytest
from conftest import toy

from resim import LinkFault
from resim.executor import TimingModel
from resim.methods.adaptra import Adaptra, adapted_warmup, eq1_violations, initial_warmup
from resim.methods.base import Context, build_plan, checkpoint_restart_layouts, evaluate, run_method
from resim.policies import QuotaPriorityPolicy
from resim.sim import ListScheduler, local_rank


def test_algorithm_1_balances_slack():
    assert initial_warmup(4, 7, 100) == [7, 5, 3, 1]
    assert initial_warmup(4, 8, 100) == [8, 5, 3, 1]
    assert initial_warmup(4, 100, 12) == [12, 8, 4, 1]
    assert initial_warmup(1, 5, 9) == [5]


def test_algorithm_2_from_eq1():
    # A 20 ms delay on link 0 with t = 10 ms needs Delta_0 = ceil((10 + 10 + 40) / 20) = 3.
    x = adapted_warmup(30, [10] * 4, [10] * 4, [20.0, 0.0, 0.0])
    assert x[3] == 1
    assert x[0] - x[1] == 3
    assert eq1_violations(x, [10] * 4, [10] * 4, [20.0, 0.0, 0.0]) == []


def _zb_order_planned_without_delay(x):
    ctx = Context.build(toy())
    plan = build_plan("zb", checkpoint_restart_layouts(ctx, [0]), split=True)
    rank = local_rank(plan)
    quota = {wid: x[s] for s, wid in enumerate(plan.routes[0])}
    ListScheduler(plan, TimingModel(plan, ctx.truth, ctx.cost, blocking=False),
                  QuotaPriorityPolicy(quota, key=lambda op: (rank[op.mb], op.mb))).run()
    return plan


@pytest.mark.parametrize("delay,expected", [(0, 390), (10, 400), (20, 440)])
def test_reproduces_paper_fig_4_and_5(delay, expected):
    """A ZeroBubble order with slack 2 (x = [7, 5, 3, 1]) absorbs a 10 ms delay and cascades at 20 ms."""
    plan = _zb_order_planned_without_delay([7, 5, 3, 1])
    links = [LinkFault(dp=0, stage=0, extra_latency_ms=delay)] if delay else []
    _, metrics, issues = evaluate(plan, Context.build(toy(links=links)))
    assert not issues
    assert metrics.iteration_ms == pytest.approx(expected)


def test_adaptation_beats_a_static_order_under_delay():
    links = [LinkFault(dp=0, stage=0, extra_latency_ms=30)]
    static = evaluate(_zb_order_planned_without_delay([7, 5, 3, 1]), Context.build(toy(links=links)))[1]
    adapted = run_method(Adaptra(), toy(links=links)).metrics
    assert adapted.iteration_ms < static.iteration_ms


def test_slow_link_triggers_algorithm_2_and_delegation():
    links = [LinkFault(dp=0, stage=1, extra_latency_ms=80)]
    result = run_method(Adaptra(), toy(mbs=24, links=links))
    assert not result.issues
    assert result.plan.delegated
    assert any("Algorithm 2" in d for d in result.plan.decisions)
