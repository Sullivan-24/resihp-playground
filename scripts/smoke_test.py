"""End-to-end smoke test against a running playground (stdlib only).

    python scripts/smoke_test.py http://127.0.0.1:7860
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request


def request(base: str, path: str, body: dict | None = None, timeout: float = 120.0):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        raw = response.read().decode()
        return json.loads(raw) if response.headers.get_content_type() == "application/json" else raw


def wait_until_healthy(base: str, seconds: float = 180.0) -> None:
    deadline = time.monotonic() + seconds
    while True:
        try:
            if request(base, "/api/health", timeout=5)["ok"]:
                return
        except OSError:
            pass
        if time.monotonic() > deadline:
            raise SystemExit(f"{base} did not become healthy within {seconds:.0f} s")
        time.sleep(2)


def main() -> None:
    base = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:7860").rstrip("/")
    wait_until_healthy(base)

    page = request(base, "/")
    assert '<div id="root">' in page, "frontend is not served"

    catalog = request(base, "/api/catalog")
    presets = {p["id"]: p for p in catalog["presets"]}
    defaults = [m["name"] for m in catalog["methods"] if m["default"]]

    t0 = time.perf_counter()
    mixed = request(base, "/api/simulate", {"scenario": presets["mixed"]["scenario"], "methods": defaults})
    elapsed = time.perf_counter() - t0
    by_name = {r["method"]: r for r in mixed["results"]}
    invalid = [name for name, r in by_name.items() if r["feasible"] and not r["valid"]]
    assert not invalid, f"invalid plans: {invalid}"
    ours = by_name["resihp"]["metrics"]["throughput"]
    best = max(r["metrics"]["throughput"] for n, r in by_name.items() if r["metrics"] and n not in ("resihp", "fault_free"))
    assert ours > best, f"ResiHP {ours:.2f} vs best baseline {best:.2f} on the mixed preset"

    timeline_preset = catalog["timelinePresets"][0]["request"]
    timeline = request(base, "/api/timeline", dict(timeline_preset, methods=defaults))
    assert len(timeline["results"]) == len(defaults)

    print(f"smoke test passed: {len(by_name)} methods on 'mixed' in {elapsed:.2f} s "
          f"(ResiHP {ours:.2f} vs best baseline {best:.2f} samples/s); timeline ok")


if __name__ == "__main__":
    main()
