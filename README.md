# ResiHP Playground

An interactive simulator for studying how LLM training systems recover from slow or failed hardware. It accompanies
[ResiHP: Taming LLM Training Failures with Dynamic Hybrid Parallelism](https://arxiv.org/abs/2605.06374).

The repository holds two things:

* **`resim/`** — a stateless engine that plans and simulates one training iteration of a hybrid-parallel
  (TP × DP × PP) LLM job under device and link failures. Every system emits a *plan*; one event-driven
  executor replays all plans under the same cost, communication and memory models, and validates each one.
* **`webapp/`** — a React playground with a FastAPI backend. Inject GPU, node or link failures and compare
  how the systems re-plan. Explore throughput, per-worker schedules, memory and recovery over time.

This project was extracted from [`PipelineSimulator` at `a1c7824`](https://github.com/Sullivan-24/PipelineSimulator/tree/a1c7824f1d20d559245ee2b3e14385ab57ccab59).
The reported results are simulations based on an analytic cost model.

## Systems compared

| System | Source | What it knows |
|---|---|---|
| **ResiHP** (ours) | this paper, §6 | fail-stop and fail-slow |
| Greyhound / Falcon | ATC'25, re-implemented from the paper | fail-slow after detection |
| ReCycle | SOSP'24, re-implemented from the paper (MILP via OR-Tools CP-SAT or Gurobi) | fail-stop only |
| Oobleck | SOSP'23, ported from the `sosp23-artifact` branch | fail-stop only |
| Adaptra | re-implemented from the paper | fail-slow after detection |
| No mitigation | Megatron default | nothing |
| Fault-free | the same job on a healthy cluster | n/a |

`recycle_plus` and `oobleck_plus` add Greyhound's fail-slow detection to ReCycle and Oobleck, and
`greyhound_oracle` tunes Greyhound's micro-batch counts against ground truth — both exist so the
baselines are compared at their strongest.

## Fairness protocol

Before any failure, **every system runs the same plan**: the layer partition and per-worker operation
order the simulator finds fastest on the healthy cluster. All systems therefore tie at the fault-free
throughput, and any gap under failures comes from failure handling alone. Each system then plans only
with what it would actually know, and every plan is executed and validated on the true cluster.
Orthogonal optimizations (blocking vs overlapped P2P, ReCycle's staggered optimizer, overlapped
gradient reduction) are global switches applied to all systems.

The playground's Methodology tab spells this out, including how faithfully each baseline follows its
paper and what the engine has been validated against.

## Run the playground locally

With Docker (same image the CI builds and tests):

```bash
docker build -t resihp-playground .
docker run --rm -p 7860:7860 resihp-playground      # then open http://127.0.0.1:7860
```

Without Docker, use Python 3.11 or later and Node.js with npm (CI uses Node.js 20):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[web]"
(cd webapp/frontend && npm ci && npm run build)
python -m webapp.backend.precompute                  # optional: makes the presets load instantly
python -m uvicorn webapp.backend.app:app --port 7860
```

Open http://127.0.0.1:7860 to use the playground.

## Use the engine directly

```python
from resim.presets import scenario_presets
from resim.methods.base import run_method
from resim.registry import METHODS

scenario = next(p for p in scenario_presets() if p["id"] == "mixed")["scenario"]
result = run_method(METHODS["resihp"], scenario)
print(result.metrics.throughput, result.valid, result.plan.decisions)
```

A `Scenario` (model, hardware, parallelism, injected failures, options) fully determines a run, so
results are reproducible and cacheable. See `resim/spec.py`.

## Development

```bash
python -m pip install -e ".[web,dev]"
python -m pytest                          # engine, API, fairness and paper-trend tests
ruff check resim tests/resim webapp/backend scripts
python scripts/bench_presets.py          # per-preset leaderboard
python scripts/bench_presets.py --healthy    # all systems must tie on a healthy cluster
python scripts/check_translations.py     # every backend sentence has a Chinese translation
```

CI runs all of the above, builds the Docker image, starts the container and runs
`scripts/smoke_test.py` against it.

## Deploy as a Hugging Face Space

```bash
scripts/stage_space.sh                   # clean copy in build/space (~540 KB)
hf repos create <user>/resihp-playground --type space --space-sdk docker --public
hf upload <user>/resihp-playground build/space . --type space
```

For Docker SDK configuration and hosting options, see the [Docker Spaces documentation](https://huggingface.co/docs/hub/spaces-sdks-docker).

## Third-party code

The Oobleck baseline ports parts of the [SOSP ’23 artifact](https://github.com/SymbioticLab/Oobleck/tree/796655600207cfb59fae5804740ff720f7428fc5).
Its tests reproduce cases from the [upstream template generator](https://github.com/SymbioticLab/Oobleck/blob/f900c94ae0db1d347e68f3db91b7776070b2cb69/rust/pipeline_template_generator.rs).
The upstream MIT notice for those parts is included in [`resim/methods/oobleck.MIT.txt`](resim/methods/oobleck.MIT.txt).
