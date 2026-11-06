"""Process-pool execution with scenario-keyed result caches.

Preset results can be precomputed into `cache/presets.json` (see `precompute.py`),
so the shipped scenarios load instantly; anything else is simulated on demand.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from collections import OrderedDict
from collections.abc import AsyncIterator
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from resim.registry import DEFAULT_METHODS, METHODS
from resim.spec import Scenario
from resim.timeline import TimelineRequest, run_timeline

from .serialize import method_payload, timeline_payload

PRESET_CACHE = Path(__file__).resolve().parent / "cache" / "presets.json"


def _warm() -> bool:
    import resim.solvers.cpsat  # noqa: F401  (loads OR-Tools once per worker)

    return True


def run_method_payload(scenario_json: dict, name: str) -> dict:
    from resim.methods.base import run_method

    scenario = Scenario.model_validate(scenario_json)
    method = METHODS[name]
    return method_payload(method, run_method(method, scenario), scenario)


def run_timeline_payload(request_json: dict) -> list[dict]:
    request = TimelineRequest.model_validate(request_json)
    return [timeline_payload(r) for r in run_timeline(request).values()]


def timeline_key(request: TimelineRequest) -> str:
    """Hash of a timeline request; the method list is order-insensitive."""
    payload = request.model_dump(mode="json")
    payload["methods"] = sorted(request.methods or DEFAULT_METHODS)
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


class _LRU(OrderedDict):
    def __init__(self, size: int):
        super().__init__()
        self.size = size

    def get_fresh(self, key: str):
        if key in self:
            self.move_to_end(key)
            return self[key]
        return None

    def put(self, key: str, value) -> None:
        self[key] = value
        self.move_to_end(key)
        while len(self) > self.size:
            self.popitem(last=False)


class Runner:
    def __init__(self, workers: int | None = None, cache_size: int = 512, processes: bool | None = None,
                 preset_cache: Path | None = PRESET_CACHE):
        if processes is None:
            processes = os.environ.get("RESIM_EXECUTOR", "process") != "thread"
        self.workers = workers or int(os.environ.get("RESIM_WORKERS", max(1, min(4, os.cpu_count() or 1))))
        self.pool: Executor = (ProcessPoolExecutor if processes else ThreadPoolExecutor)(max_workers=self.workers)
        self.cache: _LRU = _LRU(cache_size)
        self.timelines: _LRU = _LRU(64)
        self.presets: dict[str, dict] = {}
        self.preset_timelines: dict[str, list[dict]] = {}
        if preset_cache is not None and preset_cache.exists():
            data = json.loads(preset_cache.read_text())
            self.presets = data.get("methods", {})
            self.preset_timelines = data.get("timelines", {})

    def warm(self) -> None:
        for future in [self.pool.submit(_warm) for _ in range(self.workers)]:
            future.result()

    def _cached(self, key: str) -> dict | None:
        return self.presets.get(key) or self.cache.get_fresh(key)

    async def stream(self, scenario: Scenario, names: list[str]) -> AsyncIterator[dict]:
        loop = asyncio.get_running_loop()
        key = scenario.key()
        payload = scenario.model_dump(mode="json")
        pending = {}
        for name in names:
            hit = self._cached(f"{key}:{name}")
            if hit is not None:
                yield hit
            else:
                future = asyncio.ensure_future(loop.run_in_executor(self.pool, run_method_payload, payload, name))
                pending[future] = name
        for future in asyncio.as_completed(list(pending)):
            result = await future
            self.cache.put(f"{key}:{result['method']}", result)
            yield result

    async def timeline(self, request: TimelineRequest) -> list[dict]:
        key = timeline_key(request)
        hit = self.preset_timelines.get(key) or self.timelines.get_fresh(key)
        if hit is not None:
            return hit
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(self.pool, run_timeline_payload, request.model_dump(mode="json"))
        self.timelines.put(key, result)
        return result

    def shutdown(self) -> None:
        self.pool.shutdown(cancel_futures=True)
