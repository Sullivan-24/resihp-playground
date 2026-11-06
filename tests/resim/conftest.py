from __future__ import annotations

import pytest

from resim import CustomCosts, FailureSpec, GpuFault, LinkFault, ModelSpec, Options, ParallelSpec, Scenario


def toy(pp: int = 4, mbs: int = 12, dp: int = 1, schedule: str = "zbh1", f: float = 10, b: float = 10,
        w: float = 10, links: list[LinkFault] | None = None, gpus: list[GpuFault] | None = None,
        tp: int = 1, **options) -> Scenario:
    """Explicit-cost scenario with one layer per stage, as in the papers' toy figures."""
    opts = {"include_sync": False, "enforce_memory": False, "solver_time_limit_s": 2.0} | options
    return Scenario(
        model=ModelSpec(num_layers=pp, num_heads=8, num_kv_heads=8),
        parallel=ParallelSpec(tp=tp, pp=pp, dp=dp, microbatches_per_replica=mbs, schedule=schedule),
        custom_costs=CustomCosts(f_ms=f, b_ms=b, w_ms=w),
        failures=FailureSpec(links=links or [], gpus=gpus or []),
        options=Options(**opts),
    )


@pytest.fixture
def toy_scenario():
    return toy


def llama13b(failures: FailureSpec | None = None, **options) -> Scenario:
    return Scenario(failures=failures or FailureSpec(), options=Options(solver_time_limit_s=2.0, **options))
