---
title: ResiHP Playground
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: Inject failures into hybrid-parallel LLM training
tags:
  - pipeline-parallelism
  - fault-tolerance
  - llm-training
  - simulation
---

# ResiHP Playground

Interactive companion to [ResiHP: Taming LLM Training Failures with Dynamic Hybrid Parallelism](https://arxiv.org/abs/2605.06374).

Pick a model, a cluster and a TP × DP × PP layout, then click GPUs to make them slow or crash them, slow down links
between stages, or take out a whole node. The playground plans the same job with ResiHP and with every baseline, replays
all plans on one validated event-driven executor, and shows throughput, per-worker schedules (Gantt), memory and the
decisions each system made.

* **Schedule** compares ResiHP, Greyhound (ATC'25), ReCycle (SOSP'24, MILP via OR-Tools CP-SAT), Oobleck (SOSP'23,
  ported from the artifact), Adaptra, their fail-slow-aware variants, Megatron without mitigation, and the fault-free job.
* **Failure timeline** replays a trace of failures over hundreds of iterations, with each system's detection latency,
  reconfiguration cost and checkpoint rollback.
* **Methodology** lists the fairness protocol, how faithfully each baseline follows its paper, and the validation evidence.

## Fairness protocol in one paragraph

Every system starts from the same healthy plan (the layer partition and per-worker order the simulator finds fastest on
the fault-free cluster), so all systems tie before any failure. Each system then plans only with what it would know
(for example, vanilla ReCycle and Oobleck never see slow GPUs), and every plan is executed and validated on the true
cluster under the same cost, communication and memory models. Orthogonal optimizations (blocking vs overlapped P2P,
ReCycle's staggered optimizer, overlapped gradient reduction) are global switches applied to every system.

## Run locally

```bash
pip install -e ".[web]"
cd webapp/frontend && npm ci && npm run build && cd ../..
python -m webapp.backend.precompute      # optional: instant presets
uvicorn webapp.backend.app:app --port 7860
```

All numbers are simulation results from an analytic cost model; see the Methodology tab for the assumptions.
