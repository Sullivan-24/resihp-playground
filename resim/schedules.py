"""Static per-stage operation orders for the standard pipeline schedules."""

from __future__ import annotations

from collections.abc import Sequence

from .plan import B, F, Op, W


def one_f_one_b(num_stages: int, stage: int, mbs: Sequence[int], split: bool) -> list[Op]:
    """Megatron 1F1B: S-s-1 warm-up forwards, steady F/B pairs, cool-down backwards."""
    n = len(mbs)
    warmup = min(num_stages - stage - 1, n)
    ops: list[Op] = []
    f = b = 0
    for _ in range(warmup):
        ops.append(Op(F, mbs[f], stage))
        f += 1
    while b < n:
        if f < n:
            ops.append(Op(F, mbs[f], stage))
            f += 1
        ops.append(Op(B, mbs[b], stage))
        if split:
            ops.append(Op(W, mbs[b], stage))
        b += 1
    return ops


def zb_h1(num_stages: int, stage: int, mbs: Sequence[int], warmup_c: int = 1) -> list[Op]:
    """ZB-H1 (Qi et al.), following the reference hand schedule: stage r defers its
    first r weight-gradient ops to the end, keeping 1F1B's peak activation memory."""
    n = len(mbs)
    warmup = (num_stages - stage - 1) * warmup_c
    ops: list[Op] = []
    f = b = w = 0
    for _ in range(warmup):
        if f < n:
            ops.append(Op(F, mbs[f], stage))
            f += 1
    for i in range(max(n, num_stages)):
        if warmup + i < n and f < n:
            ops.append(Op(F, mbs[f], stage))
            f += 1
        if b < n:
            ops.append(Op(B, mbs[b], stage))
            b += 1
        if warmup + i >= (num_stages - 1) * warmup_c and w < b:
            ops.append(Op(W, mbs[w], stage))
            w += 1
    while w < n:
        ops.append(Op(W, mbs[w], stage))
        w += 1
    return ops


def stage_order(schedule: str, num_stages: int, stage: int, mbs: Sequence[int], split: bool) -> list[Op]:
    if schedule == "zbh1":
        return zb_h1(num_stages, stage, mbs)
    return one_f_one_b(num_stages, stage, mbs, split)


def schedule_splits_backward(schedule: str) -> bool:
    return schedule == "zbh1"
