"""Executor semantics: route times, blocking sends, deadlocks and memory accounting."""

from __future__ import annotations

import pytest
from conftest import toy

from resim import LinkFault
from resim.executor import TimingModel, replay
from resim.methods.base import Context, build_plan, checkpoint_restart_layouts, static_orders
from resim.plan import F, Op


def _plan(scenario, schedule="1f1b"):
    ctx = Context.build(scenario)
    plan = build_plan("t", checkpoint_restart_layouts(ctx, [0]), split=schedule == "zbh1")
    static_orders(plan, schedule)
    return ctx, plan


def test_route_time_delays_data_but_not_independent_work():
    ctx, plan = _plan(toy(pp=2, mbs=2))
    base = replay(plan, TimingModel(plan, ctx.truth, ctx.cost, blocking=False), ctx.cost)
    plan.route_time[(1, 1)] = 100.0
    delayed = replay(plan, TimingModel(plan, ctx.truth, ctx.cost, blocking=False), ctx.cost)
    assert delayed.start[Op(F, 1, 1)] >= 100.0
    assert delayed.start[Op(F, 1, 0)] == base.start[Op(F, 1, 0)]


def test_blocking_send_stalls_the_sender():
    links = [LinkFault(dp=0, stage=0, extra_latency_ms=25)]
    ctx, plan = _plan(toy(pp=2, mbs=4, links=links))
    free = replay(plan, TimingModel(plan, ctx.truth, ctx.cost, blocking=False), ctx.cost)
    blocked = replay(plan, TimingModel(plan, ctx.truth, ctx.cost, blocking=True), ctx.cost)
    assert blocked.makespan > free.makespan
    assert blocked.start[Op(F, 1, 0)] >= blocked.end[Op(F, 0, 0)] + 25


def test_inconsistent_order_is_reported_as_deadlock():
    ctx, plan = _plan(toy(pp=2, mbs=2))
    first = plan.routes[0][0]
    plan.orders[first] = list(reversed(plan.orders[first]))
    trace = replay(plan, TimingModel(plan, ctx.truth, ctx.cost, blocking=False), ctx.cost)
    assert trace.deadlock


def test_memory_returns_to_static_level():
    ctx, plan = _plan(toy(pp=4, mbs=8, enforce_memory=True), schedule="zbh1")
    trace = replay(plan, TimingModel(plan, ctx.truth, ctx.cost, blocking=False), ctx.cost)
    for wid, curve in trace.memory.items():
        assert curve[-1][1] == pytest.approx(trace.static_bytes[wid])
        assert trace.peak_bytes[wid] > trace.static_bytes[wid]
