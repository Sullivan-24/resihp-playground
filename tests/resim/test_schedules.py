"""Static schedules and the executor against closed-form pipeline times."""

from __future__ import annotations

import pytest
from conftest import toy

from resim.methods.base import run_method
from resim.methods.reference import FaultFree
from resim.plan import B, F, W
from resim.schedules import one_f_one_b, zb_h1


@pytest.mark.parametrize("pp,mbs", [(2, 4), (4, 8), (4, 12), (8, 16)])
def test_1f1b_matches_closed_form(pp, mbs):
    result = run_method(FaultFree(), toy(pp=pp, mbs=mbs, schedule="1f1b"))
    assert not result.issues
    assert result.metrics.iteration_ms == pytest.approx((mbs + pp - 1) * 30)


@pytest.mark.parametrize("pp,mbs", [(2, 4), (4, 8), (4, 12), (8, 16)])
def test_zb_h1_bubble_is_p_minus_1_times_f_plus_b_minus_w(pp, mbs):
    result = run_method(FaultFree(), toy(pp=pp, mbs=mbs, schedule="zbh1"))
    assert not result.issues
    assert result.metrics.iteration_ms == pytest.approx(mbs * 30 + (pp - 1) * 10)


def test_orders_cover_every_op_once():
    for stage in range(4):
        ops = one_f_one_b(4, stage, list(range(6)), split=True)
        assert sorted((op.kind, op.mb) for op in ops) == sorted((k, m) for k in (F, B, W) for m in range(6))
        zb = zb_h1(4, stage, list(range(6)))
        assert sorted((op.kind, op.mb) for op in zb) == sorted((k, m) for k in (F, B, W) for m in range(6))


def test_zb_h1_defers_first_r_weight_grads():
    order = zb_h1(4, 3, list(range(8)))
    kinds = [op.kind for op in order]
    assert kinds[-3:] == [W, W, W]
    assert kinds.index(W) > kinds.index(B)
