"""Scenario specification: model, hardware, parallelism, injected failures and options.

Every simulation is a pure function of a `Scenario`, so the web backend can hash,
cache and run scenarios concurrently without shared state.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class ModelSpec(BaseModel):
    name: str = "LLaMA2-13B"
    num_layers: int = Field(40, ge=1)
    hidden_size: int = Field(5120, ge=64)
    ffn_hidden_size: int = Field(13824, ge=64)
    num_heads: int = Field(40, ge=1)
    num_kv_heads: int = Field(40, ge=1)
    vocab_size: int = Field(32000, ge=1)
    seq_len: int = Field(4096, ge=1)
    micro_batch_size: int = Field(1, ge=1)
    gated_mlp: bool = True

    @property
    def kv_hidden(self) -> int:
        return self.hidden_size * self.num_kv_heads // self.num_heads

    @property
    def params_per_layer(self) -> int:
        h, kv, i = self.hidden_size, self.kv_hidden, self.ffn_hidden_size
        attention = h * (h + 2 * kv) + h * h
        mlp = (3 if self.gated_mlp else 2) * h * i
        return attention + mlp + 2 * h

    @property
    def embedding_params(self) -> int:
        return self.vocab_size * self.hidden_size


class HardwareSpec(BaseModel):
    name: str = "A100-80GB"
    peak_tflops: float = Field(312.0, gt=0)
    gemm_efficiency: float = Field(0.72, gt=0, le=1)
    attention_efficiency: float = Field(0.55, gt=0, le=1)
    hbm_gb: float = Field(80.0, gt=0)
    hbm_bandwidth_gbs: float = Field(1555.0, gt=0)
    usable_memory_fraction: float = Field(0.9, gt=0, le=1)
    gpus_per_node: int = Field(8, ge=1)
    nvlink_gbs: float = Field(250.0, gt=0)
    ib_gbs: float = Field(25.0, gt=0)
    p2p_latency_ms: float = Field(0.02, ge=0)
    pcie_gbs: float = Field(25.0, gt=0)


class ParallelSpec(BaseModel):
    tp: int = Field(4, ge=1)
    pp: int = Field(4, ge=1)
    dp: int = Field(2, ge=1)
    microbatches_per_replica: int = Field(8, ge=1)
    schedule: Literal["1f1b", "zbh1"] = "zbh1"
    distributed_optimizer: bool = True

    @model_validator(mode="after")
    def _tp_power_of_two(self) -> ParallelSpec:
        if self.tp & (self.tp - 1):
            raise ValueError(f"tp must be a power of two, got {self.tp}")
        return self

    @property
    def world_size(self) -> int:
        return self.tp * self.pp * self.dp

    @property
    def global_microbatches(self) -> int:
        return self.dp * self.microbatches_per_replica


class GpuFault(BaseModel):
    dp: int = Field(ge=0)
    pp: int = Field(ge=0)
    tp: int = Field(ge=0)
    kind: Literal["slow", "stop"] = "slow"
    slowdown: float = Field(1.0, ge=1.0)


class LinkFault(BaseModel):
    """Degraded link between stage `stage` and `stage + 1` of pipeline `dp` (original layout)."""

    dp: int = Field(ge=0)
    stage: int = Field(ge=0)
    extra_latency_ms: float = Field(0.0, ge=0)
    bandwidth_factor: float = Field(1.0, ge=1.0)


class FailureSpec(BaseModel):
    gpus: list[GpuFault] = Field(default_factory=list)
    links: list[LinkFault] = Field(default_factory=list)
    nodes: list[int] = Field(default_factory=list)


class CustomCosts(BaseModel):
    """Explicit per-layer costs (at the configured TP degree) instead of the analytic model."""

    f_ms: float = Field(10.0, gt=0)
    b_ms: float = Field(10.0, gt=0)
    w_ms: float = Field(10.0, gt=0)
    p2p_ms: float = Field(0.0, ge=0)
    sync_ms: float = Field(0.0, ge=0)


class Options(BaseModel):
    comm_semantics: Literal["overlapped", "blocking"] = "overlapped"
    include_sync: bool = True
    # Megatron/DeepSpeed overlap gradient reduction with the backward pass, leaving
    # only the last bucket (one layer) exposed; False exposes the whole all-reduce.
    overlap_grad_reduce: bool = True
    enforce_memory: bool = True
    failure_unit: Literal["tp_group", "node"] = "tp_group"
    solver_backend: Literal["cpsat", "gurobi"] = "cpsat"
    solver_time_limit_s: float = Field(10.0, gt=0)
    # ReCycle's Staggered Optimizer (§3.3) overlaps consecutive iterations stage by
    # stage. It is orthogonal to failure handling, so it applies to every method.
    staggered_optimizer: bool = False
    # Algorithm 1's progress-gap threshold. With delta = 0 a one-unit gap reverses
    # after each migration (Algorithm 1 updates both counters), so peers ping-pong.
    resihp_delta: int = Field(1, ge=0)


class Scenario(BaseModel):
    model: ModelSpec = Field(default_factory=ModelSpec)
    hardware: HardwareSpec = Field(default_factory=HardwareSpec)
    parallel: ParallelSpec = Field(default_factory=ParallelSpec)
    failures: FailureSpec = Field(default_factory=FailureSpec)
    options: Options = Field(default_factory=Options)
    custom_costs: CustomCosts | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Scenario:
        p, m = self.parallel, self.model
        if p.pp > m.num_layers:
            raise ValueError(f"pp ({p.pp}) cannot exceed num_layers ({m.num_layers})")
        if m.num_heads % p.tp:
            raise ValueError(f"num_heads ({m.num_heads}) must be divisible by tp ({p.tp})")
        if m.num_heads % m.num_kv_heads:
            raise ValueError("num_heads must be a multiple of num_kv_heads")
        for f in self.failures.gpus:
            if f.dp >= p.dp or f.pp >= p.pp or f.tp >= p.tp:
                raise ValueError(f"GPU fault {f} is outside the (dp, pp, tp) grid")
        for link in self.failures.links:
            if link.dp >= p.dp or link.stage >= p.pp - 1:
                raise ValueError(f"link fault {link} is outside the pipeline")
        num_nodes = math.ceil(p.world_size / self.hardware.gpus_per_node)
        for node in self.failures.nodes:
            if not 0 <= node < num_nodes:
                raise ValueError(f"node {node} does not exist (cluster has {num_nodes} nodes)")
        return self

    def key(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def healthy(self) -> Scenario:
        return self.model_copy(update={"failures": FailureSpec()}, deep=True)
