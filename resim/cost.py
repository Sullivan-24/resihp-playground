"""Analytic cost model shared by every method (compute, memory and communication).

All times are milliseconds and all sizes are bytes. Fail-slow factors are applied
by the caller, so the same model serves both a method's belief and the ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from .spec import Scenario

BF16 = 2
FP32 = 4
# Fraction of a micro-batch's activation memory released by B; W releases the rest
# (matches ACT_B_RATIO profiled for the legacy simulator).
ACT_RELEASED_BY_B = 0.5669
OPTIMIZER_BYTES_PER_PARAM = 16


@dataclass(frozen=True)
class OpTimes:
    f: float
    b: float
    w: float

    def scaled(self, k: float) -> OpTimes:
        return OpTimes(self.f * k, self.b * k, self.w * k)

    def __add__(self, other: OpTimes) -> OpTimes:
        return OpTimes(self.f + other.f, self.b + other.b, self.w + other.w)

    @property
    def total(self) -> float:
        return self.f + self.b + self.w


class CostModel:
    def __init__(self, scenario: Scenario):
        self.model = scenario.model
        self.hw = scenario.hardware
        self.par = scenario.parallel
        self.custom = scenario.custom_costs
        self.overlap_grad_reduce = scenario.options.overlap_grad_reduce
        self.num_layers = self.model.num_layers
        self._layer_times = lru_cache(maxsize=None)(self._compute_layer_times)
        self._head_times = lru_cache(maxsize=None)(self._compute_head_times)

    # ------------------------------------------------------------------ compute
    def _rates(self) -> tuple[float, float]:
        peak = self.hw.peak_tflops * 1e12
        return peak * self.hw.gemm_efficiency, peak * self.hw.attention_efficiency

    def _tp_collective_ms(self, tp: int) -> float:
        if tp == 1:
            return 0.0
        m = self.model
        nbytes = BF16 * m.seq_len * m.micro_batch_size * m.hidden_size
        return 2 * (tp - 1) / tp * nbytes / (self.hw.nvlink_gbs * 1e9) * 1e3

    def _compute_layer_times(self, tp: int) -> OpTimes:
        if self.custom is not None:
            c = self.custom
            return OpTimes(c.f_ms, c.b_ms, c.w_ms).scaled(self.par.tp / tp)
        m = self.model
        tokens = m.seq_len * m.micro_batch_size
        h, kv, i = m.hidden_size, m.kv_hidden, m.ffn_hidden_size
        mlp_mats = 3 if m.gated_mlp else 2
        gemm = 2 * tokens * (h * (h + 2 * kv) + h * h + mlp_mats * h * i)
        attention = 2 * m.micro_batch_size * m.seq_len * m.seq_len * h
        rate_gemm, rate_attn = self._rates()
        collective = self._tp_collective_ms(tp)
        f = (gemm / rate_gemm + attention / rate_attn) / tp * 1e3 + 2 * collective
        b = (gemm / rate_gemm + 2 * attention / rate_attn) / tp * 1e3 + 2 * collective
        w = (gemm / rate_gemm) / tp * 1e3
        return OpTimes(f, b, w)

    def _compute_head_times(self, tp: int) -> OpTimes:
        if self.custom is not None:
            return OpTimes(0.0, 0.0, 0.0)
        m = self.model
        flops = 2 * m.seq_len * m.micro_batch_size * m.hidden_size * m.vocab_size
        rate_gemm, _ = self._rates()
        t = flops / rate_gemm / tp * 1e3
        return OpTimes(t, t, t)

    def layer_times(self, tp: int) -> OpTimes:
        return self._layer_times(tp)

    def head_times(self, tp: int) -> OpTimes:
        return self._head_times(tp)

    def stage_times(self, layers: tuple[int, int], tp: int) -> OpTimes:
        start, end = layers
        lt = self._layer_times(tp)
        n = end - start
        times = OpTimes(n * lt.f, n * lt.b, n * lt.w)
        if end == self.num_layers:
            times = times + self._head_times(tp)
        return times

    # ------------------------------------------------------------------ memory
    def stage_params(self, layers: tuple[int, int]) -> int:
        start, end = layers
        params = (end - start) * self.model.params_per_layer
        if start == 0:
            params += self.model.embedding_params
        if end == self.num_layers:
            params += self.model.embedding_params
        return params

    def static_bytes(self, layers: tuple[int, int], tp: int, n_replicas: int) -> float:
        params = self.stage_params(layers) / tp
        shards = max(1, n_replicas) if self.par.distributed_optimizer else 1
        return params * (BF16 + FP32 + 3 * FP32 / shards)

    def activation_bytes(self, layers: tuple[int, int], tp: int) -> float:
        m = self.model
        start, end = layers
        h, kv, i = m.hidden_size, m.kv_hidden, m.ffn_hidden_size
        mlp = 4 * i if m.gated_mlp else 2 * i
        per_layer = BF16 * m.seq_len * m.micro_batch_size * (6 * h + 2 * kv + mlp) / tp
        nbytes = (end - start) * per_layer
        if end == self.num_layers:
            nbytes += FP32 * m.seq_len * m.micro_batch_size * m.vocab_size / tp
        return nbytes

    def capacity_bytes(self) -> float:
        return self.hw.hbm_gb * 1e9 * self.hw.usable_memory_fraction

    def activation_slots(self, layers: tuple[int, int], tp: int, n_replicas: int) -> int:
        free = self.capacity_bytes() - self.static_bytes(layers, tp, n_replicas)
        act = self.activation_bytes(layers, tp)
        return int(free // act) if act > 0 else 1 << 30

    # ----------------------------------------------------------- communication
    def message_bytes(self) -> float:
        m = self.model
        return BF16 * m.seq_len * m.micro_batch_size * m.hidden_size

    def p2p_ms(self, tp_src: int, tp_dst: int, same_node: bool, link: tuple[float, float]) -> float:
        extra_ms, bandwidth_factor = link
        if self.custom is not None:
            return self.custom.p2p_ms * bandwidth_factor + extra_ms
        nbytes = self.message_bytes()
        if same_node:
            seconds = nbytes / (self.hw.nvlink_gbs * 1e9)
        else:
            # Scatter over the larger TP degree, one copy per GPU pair over IB, then
            # an NVLink all-gather on the receiver (ResiHP Fig. 7 / Megatron scatter-gather).
            k = min(tp_src, tp_dst)
            seconds = (nbytes / k) / (self.hw.ib_gbs * 1e9)
            seconds += (tp_dst - 1) / tp_dst * nbytes / (self.hw.nvlink_gbs * 1e9)
        return self.hw.p2p_latency_ms + seconds * 1e3 * bandwidth_factor + extra_ms

    def host_staging_ms(self, chunks: int = 8) -> float:
        """Extra latency of Adaptra's CPU-side delegation: the D2H, RDMA and H2D copies are
        pipelined in chunks, so only one chunk's copy on each side is exposed."""
        if self.custom is not None:
            return 0.0
        return 2 * self.message_bytes() / chunks / (self.hw.pcie_gbs * 1e9) * 1e3

    def allreduce_ms(self, nbytes: float, n: int, same_node: bool) -> float:
        if n <= 1:
            return 0.0
        bandwidth = self.hw.nvlink_gbs if same_node else self.hw.ib_gbs
        return 2 * (n - 1) / n * nbytes / (bandwidth * 1e9) * 1e3 + self.hw.p2p_latency_ms

    def sync_ms(self, layers: tuple[int, int], tp: int, n_replicas: int, same_node: bool) -> float:
        if self.custom is not None:
            return self.custom.sync_ms if n_replicas > 1 else 0.0
        if self.overlap_grad_reduce:
            # Only the bucket of the last layer to finish backward (the stage's first
            # layer, plus the embedding on stage 0) is left exposed.
            start = layers[0]
            grads = self.stage_params((start, start + 1)) / tp * BF16
        else:
            grads = self.stage_params(layers) / tp * BF16
        return self.allreduce_ms(grads, n_replicas, same_node)

    def optimizer_ms(self, layers: tuple[int, int], tp: int, n_replicas: int) -> float:
        if self.custom is not None:
            return 0.0
        shards = max(1, n_replicas) if self.par.distributed_optimizer else 1
        params = self.stage_params(layers) / tp / shards
        return params * OPTIMIZER_BYTES_PER_PARAM / (self.hw.hbm_bandwidth_gbs * 1e9) * 1e3
