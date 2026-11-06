"""Physical cluster state: GPU placement, fail-stop / fail-slow devices and degraded links.

GPUs are addressed by their slot in the original (dp, pp, tp) grid. Ranks follow
Megatron's default order (TP fastest, then DP, then PP), so TP groups and DP peers
of a stage share a node whenever they fit.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from .spec import Scenario

GpuId = tuple[int, int, int]
GroupId = tuple[int, int]

NO_LINK_FAULT: tuple[float, float] = (0.0, 1.0)


class Cluster:
    def __init__(self, scenario: Scenario, *, knows_slow: bool = True, knows_links: bool = True):
        p = scenario.parallel
        self.tp, self.pp, self.dp = p.tp, p.pp, p.dp
        self.gpus_per_node = scenario.hardware.gpus_per_node
        self.knows_slow = knows_slow
        self.knows_links = knows_links
        self._slow: dict[GpuId, float] = {}
        self._stopped: set[GpuId] = set()
        for fault in scenario.failures.gpus:
            gpu = (fault.dp, fault.pp, fault.tp)
            if fault.kind == "stop":
                self._stopped.add(gpu)
            else:
                self._slow[gpu] = max(self._slow.get(gpu, 1.0), fault.slowdown)
        failed_nodes = set(scenario.failures.nodes)
        for gpu in self.gpus():
            if self.node(gpu) in failed_nodes:
                self._stopped.add(gpu)
        self._links: dict[frozenset[GroupId], tuple[float, float]] = {}
        for link in scenario.failures.links:
            key = frozenset({(link.dp, link.stage), (link.dp, link.stage + 1)})
            self._links[key] = (link.extra_latency_ms, link.bandwidth_factor)

    def believed(self, *, knows_slow: bool, knows_links: bool) -> Cluster:
        view = object.__new__(Cluster)
        view.__dict__.update(self.__dict__)
        view.knows_slow = knows_slow
        view.knows_links = knows_links
        return view

    def gpus(self) -> Iterator[GpuId]:
        for pp in range(self.pp):
            for dp in range(self.dp):
                for tp in range(self.tp):
                    yield (dp, pp, tp)

    def rank(self, gpu: GpuId) -> int:
        dp, pp, tp = gpu
        return pp * (self.dp * self.tp) + dp * self.tp + tp

    def node(self, gpu: GpuId) -> int:
        return self.rank(gpu) // self.gpus_per_node

    def group(self, dp: int, pp: int) -> list[GpuId]:
        return [(dp, pp, tp) for tp in range(self.tp)]

    def alive(self, gpu: GpuId) -> bool:
        return gpu not in self._stopped

    def slowdown(self, gpu: GpuId) -> float:
        return self._slow.get(gpu, 1.0) if self.knows_slow else 1.0

    def true_slowdown(self, gpu: GpuId) -> float:
        return self._slow.get(gpu, 1.0)

    def worker_slowdown(self, gpus: Iterable[GpuId]) -> float:
        return max((self.slowdown(g) for g in gpus), default=1.0)

    def group_alive(self, dp: int, pp: int) -> bool:
        return all(self.alive(g) for g in self.group(dp, pp))

    def stopped(self) -> set[GpuId]:
        return set(self._stopped)

    def slow_gpus(self) -> dict[GpuId, float]:
        return dict(self._slow) if self.knows_slow else {}

    def has_fail_stop(self) -> bool:
        return bool(self._stopped)

    def has_fail_slow(self) -> bool:
        return bool(self._slow) or bool(self._links)

    def dead_groups(self, granularity: str = "tp_group") -> set[GroupId]:
        """TP groups a baseline must exclude: any stopped GPU kills its group (or its whole node)."""
        if granularity == "node":
            dead_nodes = {self.node(g) for g in self._stopped}
            dead_gpus = {g for g in self.gpus() if self.node(g) in dead_nodes}
        else:
            dead_gpus = self._stopped
        return {(dp, pp) for (dp, pp, _tp) in dead_gpus}

    def link_fault(self, a: GroupId, b: GroupId) -> tuple[float, float]:
        if not self.knows_links:
            return NO_LINK_FAULT
        return self._links.get(frozenset({a, b}), NO_LINK_FAULT)

    def link_faults(self) -> dict[frozenset[GroupId], tuple[float, float]]:
        return dict(self._links) if self.knows_links else {}
