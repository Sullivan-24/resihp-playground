"""Model, hardware, parallelism and failure presets (paper Table 3 and evaluation scenarios)."""

from __future__ import annotations

from .spec import (
    CustomCosts,
    FailureSpec,
    GpuFault,
    HardwareSpec,
    LinkFault,
    ModelSpec,
    Options,
    ParallelSpec,
    Scenario,
)
from .timeline import TimelineRequest, TraceEvent

MODELS: dict[str, ModelSpec] = {
    m.name: m
    for m in (
        ModelSpec(name="LLaMA2-7B", num_layers=32, hidden_size=4096, ffn_hidden_size=11008, num_heads=32,
                  num_kv_heads=32, vocab_size=32000),
        ModelSpec(name="LLaMA2-13B", num_layers=40, hidden_size=5120, ffn_hidden_size=13824, num_heads=40,
                  num_kv_heads=40, vocab_size=32000),
        ModelSpec(name="LLaMA2-30B", num_layers=64, hidden_size=6656, ffn_hidden_size=17920, num_heads=52,
                  num_kv_heads=52, vocab_size=32000),
        ModelSpec(name="LLaMA2-70B", num_layers=80, hidden_size=8192, ffn_hidden_size=28672, num_heads=64,
                  num_kv_heads=8, vocab_size=32000),
        ModelSpec(name="Qwen2.5-7B", num_layers=28, hidden_size=3584, ffn_hidden_size=18944, num_heads=28,
                  num_kv_heads=4, vocab_size=152064),
        ModelSpec(name="Qwen2.5-14B", num_layers=48, hidden_size=5120, ffn_hidden_size=13824, num_heads=40,
                  num_kv_heads=8, vocab_size=152064),
        ModelSpec(name="Qwen2.5-32B", num_layers=64, hidden_size=5120, ffn_hidden_size=27648, num_heads=40,
                  num_kv_heads=8, vocab_size=152064),
        ModelSpec(name="Qwen2.5-72B", num_layers=80, hidden_size=8192, ffn_hidden_size=29568, num_heads=64,
                  num_kv_heads=8, vocab_size=152064),
    )
}

HARDWARE: dict[str, HardwareSpec] = {
    h.name: h
    for h in (
        HardwareSpec(name="A100-80GB", peak_tflops=312, hbm_gb=80, hbm_bandwidth_gbs=1555, nvlink_gbs=250,
                     ib_gbs=25),
        HardwareSpec(name="H100-80GB", peak_tflops=989, gemm_efficiency=0.6, attention_efficiency=0.45,
                     hbm_gb=80, hbm_bandwidth_gbs=3350, nvlink_gbs=400, ib_gbs=50),
        HardwareSpec(name="H800-80GB", peak_tflops=989, gemm_efficiency=0.6, attention_efficiency=0.45,
                     hbm_gb=80, hbm_bandwidth_gbs=3350, nvlink_gbs=200, ib_gbs=50),
    )
}

# Paper Table 3: (TP, DP, PP) per model scale.
SCALES = {
    "Small (16 GPUs)": ParallelSpec(tp=4, dp=2, pp=2, microbatches_per_replica=8),
    "Medium (32 GPUs)": ParallelSpec(tp=4, dp=2, pp=4, microbatches_per_replica=8),
    "Large (64 GPUs)": ParallelSpec(tp=4, dp=2, pp=8, microbatches_per_replica=16),
    "XLarge (256 GPUs)": ParallelSpec(tp=4, dp=4, pp=16, microbatches_per_replica=32),
}

# Single-GPU slowdowns that cost ~35% / 55% / 70% unmitigated throughput (paper §8.3).
SEVERITY = {"weak": 1.8, "medium": 2.6, "severe": 4.0}


def _scenario(model: str, scale: str, failures: FailureSpec, **options) -> Scenario:
    return Scenario(model=MODELS[model], parallel=SCALES[scale], failures=failures, options=Options(**options))


def scenario_presets() -> list[dict]:
    slow = SEVERITY
    return [
        {
            "id": "fail-slow-medium",
            "title": "One GPU fails slow",
            "description": "A single GPU degrades (medium severity, ~55% unmitigated loss). Fig. 2 shows how one slow GPU stalls its TP group, the pipeline and every DP peer.",
            "scenario": _scenario("LLaMA2-13B", "Medium (32 GPUs)",
                                  FailureSpec(gpus=[GpuFault(dp=1, pp=2, tp=0, kind="slow", slowdown=slow["medium"])])),
        },
        {
            "id": "fail-stop-tp",
            "title": "One GPU crashes inside a TP group",
            "description": "Baselines discard the whole TP group; ResiHP keeps the surviving GPUs (§6.1).",
            "scenario": _scenario("LLaMA2-13B", "Medium (32 GPUs)",
                                  FailureSpec(gpus=[GpuFault(dp=1, pp=2, tp=0, kind="stop")])),
        },
        {
            "id": "mixed",
            "title": "Mixed: crash + fail-slow",
            "description": "One GPU crashes while another runs slow in the other DP replica (Fig. 10).",
            "scenario": _scenario("LLaMA2-13B", "Medium (32 GPUs)", FailureSpec(gpus=[
                GpuFault(dp=1, pp=2, tp=0, kind="stop"),
                GpuFault(dp=0, pp=1, tp=3, kind="slow", slowdown=slow["medium"]),
            ])),
        },
        {
            "id": "node-crash",
            "title": "A whole node crashes",
            "description": "With (TP, DP) = (4, 2) both replicas of a stage share a node: every baseline aborts, ResiHP removes the stage and keeps training.",
            "scenario": _scenario("LLaMA2-13B", "Medium (32 GPUs)", FailureSpec(nodes=[2])),
        },
        {
            "id": "slow-link",
            "title": "Congested inter-stage link",
            "description": "A cross-node link between stages 1 and 2 gains 40 ms of latency, with blocking P2P as measured in Megatron-LM (Adaptra §3.2): Adaptra's home turf.",
            "scenario": Scenario(
                model=MODELS["LLaMA2-13B"],
                parallel=SCALES["Medium (32 GPUs)"].model_copy(update={"microbatches_per_replica": 16}),
                failures=FailureSpec(links=[LinkFault(dp=0, stage=1, extra_latency_ms=40.0)]),
                options=Options(comm_semantics="blocking"),
            ),
        },
        {
            "id": "qwen-large",
            "title": "Qwen2.5-32B on 64 GPUs",
            "description": "Large scale (4, 2, 8): two crashed GPUs and a severe straggler.",
            "scenario": _scenario("Qwen2.5-32B", "Large (64 GPUs)", FailureSpec(gpus=[
                GpuFault(dp=0, pp=3, tp=1, kind="stop"),
                GpuFault(dp=1, pp=6, tp=2, kind="stop"),
                GpuFault(dp=1, pp=1, tp=0, kind="slow", slowdown=slow["severe"]),
            ])),
        },
        {
            "id": "xlarge",
            "title": "LLaMA2-70B on 256 GPUs",
            "description": "XLarge (4, 4, 16) with recurring mixed failures, as in Fig. 14.",
            "scenario": _scenario("LLaMA2-70B", "XLarge (256 GPUs)", FailureSpec(gpus=[
                GpuFault(dp=0, pp=5, tp=0, kind="stop"),
                GpuFault(dp=2, pp=11, tp=3, kind="stop"),
                GpuFault(dp=3, pp=2, tp=1, kind="stop"),
                GpuFault(dp=1, pp=8, tp=2, kind="slow", slowdown=slow["medium"]),
                GpuFault(dp=3, pp=14, tp=0, kind="slow", slowdown=slow["weak"]),
            ])),
        },
        {
            "id": "toy",
            "title": "Toy pipeline (F = B = W = 10 ms)",
            "description": "Explicit costs, like the ZeroBubble playground: 3 DP x 4 PP, one crash and one 2x straggler.",
            "scenario": Scenario(
                model=ModelSpec(name="toy", num_layers=4, num_heads=8, num_kv_heads=8),
                parallel=ParallelSpec(tp=1, pp=4, dp=3, microbatches_per_replica=8),
                custom_costs=CustomCosts(f_ms=10, b_ms=10, w_ms=10, p2p_ms=1),
                failures=FailureSpec(gpus=[GpuFault(dp=1, pp=2, tp=0, kind="stop"),
                                           GpuFault(dp=2, pp=0, tp=0, kind="slow", slowdown=2.0)]),
                options=Options(include_sync=False, enforce_memory=False),
            ),
        },
    ]


def timeline_presets() -> list[dict]:
    return [
        {
            "id": "mixed-trace",
            "title": "Mixed failures over 300 iterations",
            "description": "Fail-slow, two crashes and a recovery (Fig. 14 style).",
            "request": TimelineRequest(
                scenario=_scenario("LLaMA2-13B", "Medium (32 GPUs)", FailureSpec()),
                iterations=300,
                events=[
                    TraceEvent(iteration=30, kind="slow", dp=1, pp=2, tp=0, slowdown=SEVERITY["medium"]),
                    TraceEvent(iteration=90, kind="stop", dp=0, pp=1, tp=3),
                    TraceEvent(iteration=170, kind="recover", dp=1, pp=2, tp=0),
                    TraceEvent(iteration=220, kind="stop", dp=1, pp=3, tp=1),
                ],
            ),
        },
        {
            "id": "frequent-crashes",
            "title": "Frequent crashes (Table 6)",
            "description": "A GPU crashes every 60 iterations without recovery, leaving half the cluster.",
            "request": TimelineRequest(
                scenario=_scenario("LLaMA2-13B", "Medium (32 GPUs)", FailureSpec()),
                iterations=360,
                events=[
                    TraceEvent(iteration=60, kind="stop", dp=0, pp=0, tp=1),
                    TraceEvent(iteration=120, kind="stop", dp=1, pp=3, tp=2),
                    TraceEvent(iteration=180, kind="stop", dp=0, pp=2, tp=0),
                    TraceEvent(iteration=240, kind="stop", dp=1, pp=1, tp=3),
                    TraceEvent(iteration=300, kind="stop", dp=0, pp=3, tp=2),
                ],
            ),
        },
    ]
