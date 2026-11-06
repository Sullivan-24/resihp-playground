export type Kind = 0 | 1 | 2;

export interface ModelSpec {
  name: string;
  num_layers: number;
  hidden_size: number;
  ffn_hidden_size: number;
  num_heads: number;
  num_kv_heads: number;
  vocab_size: number;
  seq_len: number;
  micro_batch_size: number;
  gated_mlp: boolean;
}

export interface HardwareSpec {
  name: string;
  peak_tflops: number;
  gemm_efficiency: number;
  attention_efficiency: number;
  hbm_gb: number;
  hbm_bandwidth_gbs: number;
  usable_memory_fraction: number;
  gpus_per_node: number;
  nvlink_gbs: number;
  ib_gbs: number;
  p2p_latency_ms: number;
  pcie_gbs: number;
}

export interface ParallelSpec {
  tp: number;
  pp: number;
  dp: number;
  microbatches_per_replica: number;
  schedule: "1f1b" | "zbh1";
  distributed_optimizer: boolean;
}

export interface GpuFault {
  dp: number;
  pp: number;
  tp: number;
  kind: "slow" | "stop";
  slowdown: number;
}

export interface LinkFault {
  dp: number;
  stage: number;
  extra_latency_ms: number;
  bandwidth_factor: number;
}

export interface FailureSpec {
  gpus: GpuFault[];
  links: LinkFault[];
  nodes: number[];
}

export interface Options {
  comm_semantics: "overlapped" | "blocking";
  include_sync: boolean;
  overlap_grad_reduce: boolean;
  enforce_memory: boolean;
  failure_unit: "tp_group" | "node";
  solver_backend: "cpsat" | "gurobi";
  solver_time_limit_s: number;
  staggered_optimizer: boolean;
  resihp_delta: number;
}

export interface CustomCosts {
  f_ms: number;
  b_ms: number;
  w_ms: number;
  p2p_ms: number;
  sync_ms: number;
}

export interface Scenario {
  model: ModelSpec;
  hardware: HardwareSpec;
  parallel: ParallelSpec;
  failures: FailureSpec;
  options: Options;
  custom_costs: CustomCosts | null;
}

export interface Metrics {
  iteration_ms: number;
  compute_ms: number;
  sync_ms: number;
  throughput: number;
  tokens_per_s: number;
  bubble_ratio: number;
  peak_memory_gb: number;
  capacity_gb: number;
  migrations: number;
  workers: number;
  gpus_used: number;
  gpus_total: number;
}

export interface WorkerInfo {
  id: number;
  pipeline: number;
  stage: number;
  layers: [number, number];
  gpus: [number, number, number][];
  tp: number;
  delegated: boolean;
  busyMs: number;
  peakGb: number;
  staticGb: number;
}

/** [worker, kind (0=F 1=B 2=W), micro-batch, stage, start ms, end ms] */
export type OpTuple = [number, Kind, number, number, number, number];

export interface SolverInfo {
  backend: string;
  status: string;
  objective_ms: number | null;
  bound_ms: number | null;
  gap: number | null;
  wall_s: number;
}

export interface MethodResult {
  method: string;
  label: string;
  summary: string;
  knowledge: string;
  feasible: boolean;
  valid: boolean;
  reason: string | null;
  issues: string[];
  solveMs: number;
  decisions: string[];
  solver: SolverInfo | null;
  metrics: Metrics | null;
  workers?: WorkerInfo[];
  ops?: OpTuple[];
  mbPipeline?: number[];
  memory?: Record<string, [number, number][]>;
  makespan?: number;
  standbyGpus?: [number, number, number][];
  migrations?: [number, number, number, number, string][];
  warmup?: Record<string, number> | null;
  partition?: number[] | null;
}

export interface MethodInfo {
  name: string;
  label: string;
  summary: string;
  knowledge: string;
  default: boolean;
}

export interface Preset {
  id: string;
  title: string;
  description: string;
  scenario: Scenario;
}

export type EventKind = "slow" | "stop" | "recover" | "link" | "link_recover" | "node_stop";

export interface TraceEvent {
  iteration: number;
  kind: EventKind;
  dp: number;
  pp: number;
  tp: number;
  slowdown: number;
  stage: number;
  extra_latency_ms: number;
  node: number;
}

export type Overheads = Record<string, number>;

export interface TimelineRequest {
  scenario: Scenario;
  events: TraceEvent[];
  iterations: number;
  methods: string[] | null;
  overheads: Overheads;
}

export interface TimelinePreset {
  id: string;
  title: string;
  description: string;
  request: TimelineRequest;
}

export interface TimelineResult {
  method: string;
  label: string;
  /** [iteration, time s, throughput samples/s, cumulative samples] */
  points: [number, number, number, number][];
  notes: [number, string][];
  abortedAt: number | null;
  averageThroughput: number;
  totalTimeS: number;
  totalSamples: number;
}

export interface Catalog {
  methods: MethodInfo[];
  models: Record<string, ModelSpec>;
  hardware: Record<string, HardwareSpec>;
  scales: Record<string, ParallelSpec>;
  severity: Record<string, number>;
  presets: Preset[];
  timelinePresets: TimelinePreset[];
  defaults: { scenario: Scenario; overheads: Overheads };
}
