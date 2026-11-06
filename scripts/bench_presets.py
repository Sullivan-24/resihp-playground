"""Run every scenario preset through every default method and print a leaderboard.

    python scripts/bench_presets.py               # all presets, with failures
    python scripts/bench_presets.py --healthy     # same jobs on a healthy cluster
    python scripts/bench_presets.py mixed toy     # selected presets
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from resim.methods.base import run_method  # noqa: E402
from resim.presets import scenario_presets  # noqa: E402
from resim.registry import DEFAULT_METHODS, METHODS  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("presets", nargs="*")
    parser.add_argument("--healthy", action="store_true", help="drop the failures (fault-free baseline check)")
    parser.add_argument("--methods", nargs="*", default=DEFAULT_METHODS)
    args = parser.parse_args()

    for preset in scenario_presets():
        if args.presets and preset["id"] not in args.presets:
            continue
        scenario = preset["scenario"].healthy() if args.healthy else preset["scenario"]
        rows = []
        for name in args.methods:
            t0 = time.perf_counter()
            result = run_method(METHODS[name], scenario)
            elapsed = time.perf_counter() - t0
            throughput = result.metrics.throughput if result.metrics else 0.0
            reason = "" if result.feasible else (result.plan.reason or "")
            rows.append((name, throughput, result.valid, elapsed, reason))
        by_name = {name: thr for name, thr, *_ in rows}
        ours, ff = by_name.get("resihp", 0.0), by_name.get("fault_free", 0.0)
        best = max((thr for name, thr, *_ in rows if name not in ("resihp", "fault_free")), default=0.0)
        ratio = f"x{ours / best:.2f}" if best > 0 else "only survivor"
        keeps = f"{ours / ff:.1%}" if ff > 0 else "-"
        print(f"== {preset['id']}: ResiHP {ours:.2f} | best baseline {best:.2f} ({ratio}) | fault-free {ff:.2f} (ResiHP keeps {keeps})")
        for name, thr, valid, elapsed, reason in sorted(rows, key=lambda row: -row[1]):
            flag = "" if valid else "  INVALID" if thr > 0 else ""
            print(f"   {name:16s} {thr:8.3f} {elapsed:6.2f}s{flag} {reason[:80]}")


if __name__ == "__main__":
    main()
