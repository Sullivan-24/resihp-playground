"""Precompute every preset with every method into `cache/presets.json`.

    python -m webapp.backend.precompute

The Docker image runs this at build time so the shipped scenarios load instantly.
Keys match the live caches, so a result is only reused for an identical request.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor

from resim.presets import scenario_presets, timeline_presets
from resim.registry import DEFAULT_METHODS, METHODS

from .runner import PRESET_CACHE, run_method_payload, run_timeline_payload, timeline_key


def main() -> None:
    t0 = time.perf_counter()
    jobs = [(p["scenario"], name) for p in scenario_presets() for name in METHODS]
    with ProcessPoolExecutor() as pool:
        futures = {
            f"{scenario.key()}:{name}": pool.submit(run_method_payload, scenario.model_dump(mode="json"), name)
            for scenario, name in jobs
        }
        timelines = {}
        for preset in timeline_presets():
            request = preset["request"].model_copy(update={"methods": list(DEFAULT_METHODS)})
            timelines[timeline_key(request)] = pool.submit(run_timeline_payload, request.model_dump(mode="json"))
        methods = {key: future.result() for key, future in futures.items()}
        timelines = {key: future.result() for key, future in timelines.items()}
    PRESET_CACHE.parent.mkdir(parents=True, exist_ok=True)
    PRESET_CACHE.write_text(json.dumps({"methods": methods, "timelines": timelines}, separators=(",", ":")))
    size = PRESET_CACHE.stat().st_size / 1e6
    print(f"precomputed {len(methods)} method results and {len(timelines)} timelines "
          f"in {time.perf_counter() - t0:.1f} s -> {PRESET_CACHE} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
