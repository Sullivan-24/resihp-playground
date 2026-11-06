"""Check that every sentence the backend generates on the presets has a Chinese rule.

    python scripts/check_translations.py        # needs webapp/frontend/node_modules
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from resim.methods.base import run_method  # noqa: E402
from resim.presets import scenario_presets, timeline_presets  # noqa: E402
from resim.registry import METHODS  # noqa: E402
from resim.timeline import run_timeline  # noqa: E402


def backend_strings() -> list[str]:
    strings: set[str] = set()
    for preset in scenario_presets():
        if preset["id"] == "xlarge":
            continue
        for method in METHODS.values():
            result = run_method(method, preset["scenario"])
            strings.update(result.plan.decisions)
            if not result.feasible and result.plan.reason:
                strings.add(result.plan.reason)
    for preset in timeline_presets():
        for result in run_timeline(preset["request"]).values():
            strings.update(text for _, text in result.notes)
    return sorted(strings)


def main() -> None:
    frontend = ROOT / "webapp" / "frontend"
    with tempfile.TemporaryDirectory() as tmp:
        strings = Path(tmp) / "strings.json"
        bundle = Path(tmp) / "check.js"
        strings.write_text(json.dumps(backend_strings(), ensure_ascii=False))
        subprocess.run([str(frontend / "node_modules" / ".bin" / "esbuild"), "scripts/check-translations.ts", "--bundle",
                        "--platform=node", f"--outfile={bundle}", "--log-level=warning"], cwd=frontend, check=True)
        sys.exit(subprocess.run(["node", str(bundle), str(strings)]).returncode)


if __name__ == "__main__":
    main()
