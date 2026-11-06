"""Execution plans: the common output of every method.

A plan fixes *who* runs each op (routes) and *in which order* each worker runs its
ops (orders). Start times are not part of a plan; the ground-truth executor derives
them, so every method is judged by the same timing model.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from .cluster import GpuId

F, B, W = "F", "B", "W"


@dataclass(frozen=True, slots=True, order=True)
class Op:
    kind: str
    mb: int
    stage: int


@dataclass
class Worker:
    wid: int
    gpus: tuple[GpuId, ...]
    pipeline: int
    stage: int
    layers: tuple[int, int]

    @property
    def tp(self) -> int:
        return len(self.gpus)


@dataclass
class Plan:
    method: str
    workers: dict[int, Worker]
    split_backward: bool
    mb_pipeline: dict[int, int]
    routes: dict[int, list[int]]
    stage_layers: dict[int, list[tuple[int, int]]]
    orders: dict[int, list[Op]] = field(default_factory=dict)
    # Earliest time a (mb, stage) input may be sent to its executor; set when a
    # migration is decided mid-iteration so the transfer cannot start earlier.
    route_time: dict[tuple[int, int], float] = field(default_factory=dict)
    # Workers using Adaptra's decoupled data plane: P2P never blocks their compute,
    # each transfer pays host staging, and activations may spill to host memory.
    delegated_workers: set[int] = field(default_factory=set)
    staggered_optimizer: bool = False
    feasible: bool = True
    reason: str | None = None
    decisions: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def infeasible(cls, method: str, reason: str) -> Plan:
        return cls(
            method=method,
            workers={},
            split_backward=False,
            mb_pipeline={},
            routes={},
            stage_layers={},
            feasible=False,
            reason=reason,
        )

    @property
    def delegated(self) -> bool:
        return bool(self.delegated_workers)

    def num_stages(self, mb: int) -> int:
        return len(self.routes[mb])

    def kinds(self) -> tuple[str, ...]:
        return (F, B, W) if self.split_backward else (F, B)

    def ops(self) -> Iterator[Op]:
        for mb, route in self.routes.items():
            for stage in range(len(route)):
                for kind in self.kinds():
                    yield Op(kind, mb, stage)

    def worker_of(self, op: Op) -> int:
        return self.routes[op.mb][op.stage]

    def num_ops(self) -> int:
        return sum(len(route) for route in self.routes.values()) * len(self.kinds())

    def data_pred(self, op: Op) -> Op | None:
        last = len(self.routes[op.mb]) - 1
        if op.kind == F:
            return Op(F, op.mb, op.stage - 1) if op.stage > 0 else None
        if op.kind == B:
            return Op(B, op.mb, op.stage + 1) if op.stage < last else Op(F, op.mb, last)
        return Op(B, op.mb, op.stage)

    def data_succs(self, op: Op) -> list[Op]:
        last = len(self.routes[op.mb]) - 1
        if op.kind == F:
            return [Op(F, op.mb, op.stage + 1)] if op.stage < last else [Op(B, op.mb, last)]
        if op.kind == B:
            succs = [Op(B, op.mb, op.stage - 1)] if op.stage > 0 else []
            if self.split_backward:
                succs.append(Op(W, op.mb, op.stage))
            return succs
        return []

    def sends_to(self, op: Op) -> Op | None:
        """The op on another stage that consumes this op's output, if any."""
        last = len(self.routes[op.mb]) - 1
        if op.kind == F and op.stage < last:
            return Op(F, op.mb, op.stage + 1)
        if op.kind == B and op.stage > 0:
            return Op(B, op.mb, op.stage - 1)
        return None

    def releases_activation(self, op: Op) -> bool:
        return op.kind == (W if self.split_backward else B)

    def migrated_ops(self) -> int:
        count = 0
        for mb, route in self.routes.items():
            home = self.mb_pipeline[mb]
            count += sum(1 for wid in route if self.workers[wid].pipeline != home)
        return count
