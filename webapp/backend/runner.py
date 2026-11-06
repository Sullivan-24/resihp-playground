"""Process-pool execution with a scenario-keyed result cache."""

from __future__ import annotations

import asyncio
import os
from collections import OrderedDict
from collections.abc import AsyncIterator
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor

from resim.registry import METHODS
from resim.spec import Scenario
from resim.timeline import TimelineRequest, run_timeline

from .serialize import method_payload, timeline_payload


def _warm() -> bool:
    import resim.solvers.cpsat  # noqa: F401  (loads OR-Tools once per worker)

    return True


def _run_method(scenario_json: dict, name: str) -> dict:
    from resim.methods.base import run_method

    scenario = Scenario.model_validate(scenario_json)
    method = METHODS[name]
    return method_payload(method, run_method(method, scenario), scenario)


def _run_timeline(request_json: dict) -> list[dict]:
    request = TimelineRequest.model_validate(request_json)
    return [timeline_payload(r) for r in run_timeline(request).values()]


class Runner:
    def __init__(self, workers: int | None = None, cache_size: int = 512, processes: bool | None = None):
        if processes is None:
            processes = os.environ.get("RESIM_EXECUTOR", "process") != "thread"
        self.workers = workers or int(os.environ.get("RESIM_WORKERS", max(1, min(4, os.cpu_count() or 1))))
        self.pool: Executor = (ProcessPoolExecutor if processes else ThreadPoolExecutor)(max_workers=self.workers)
        self.cache: OrderedDict[str, dict] = OrderedDict()
        self.cache_size = cache_size

    def warm(self) -> None:
        for future in [self.pool.submit(_warm) for _ in range(self.workers)]:
            future.result()

    def _remember(self, key: str, value: dict) -> None:
        self.cache[key] = value
        self.cache.move_to_end(key)
        while len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)

    async def stream(self, scenario: Scenario, names: list[str]) -> AsyncIterator[dict]:
        loop = asyncio.get_running_loop()
        key = scenario.key()
        payload = scenario.model_dump(mode="json")
        pending = {}
        for name in names:
            cache_key = f"{key}:{name}"
            if cache_key in self.cache:
                self.cache.move_to_end(cache_key)
                yield self.cache[cache_key]
            else:
                pending[asyncio.ensure_future(loop.run_in_executor(self.pool, _run_method, payload, name))] = cache_key
        for future in asyncio.as_completed(list(pending)):
            result = await future
            self._remember(f"{key}:{result['method']}", result)
            yield result

    async def timeline(self, request: TimelineRequest) -> list[dict]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self.pool, _run_timeline, request.model_dump(mode="json"))

    def shutdown(self) -> None:
        self.pool.shutdown(cancel_futures=True)
