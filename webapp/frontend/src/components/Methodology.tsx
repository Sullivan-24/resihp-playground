import { METHOD_ZH } from "../i18n";
import { methodColor } from "../lib";
import { useApp } from "../store";
import { Panel } from "./ui";

type Bi = { en: string; zh: string };

const PRINCIPLES: Bi[] = [
  { en: "One engine, one ground truth. Every system emits a plan (who runs each op, in which order); a single event-driven executor replays all plans under the same costs, communication model and memory model.", zh: "同一引擎、同一真值：每个系统只输出方案（谁执行哪个算子、按什么顺序），由同一个事件驱动执行器在相同的代价、通信与显存模型下回放。" },
  { en: "One healthy starting point. Before any failure, every system runs the same plan: the layer partition and per-worker order the simulator finds fastest on the healthy cluster. All systems therefore tie at the fault-free throughput, and every gap under failures comes from failure handling alone. Systems that ship a fixed 1F1B/ZB-H1 schedule (Greyhound, Oobleck, Megatron) are strengthened by this.", zh: "同一健康起点：故障发生前，所有系统运行同一个方案，即仿真器在健康集群上求得的最快层切分与各 worker 算子顺序。因此所有系统的无故障吞吐完全相同，故障下的差距只来自各自的容错策略。对于原本使用固定 1F1B/ZB-H1 调度的系统（Greyhound、Oobleck、Megatron），这相当于加强了基线。" },
  { en: "Each system plans only with what it would know. Vanilla ReCycle and Oobleck never see fail-slow devices; Greyhound and Adaptra see them after detection; ResiHP sees both. Plans are then executed on the true cluster.", zh: "每个系统只用它实际能感知的信息做规划：原版 ReCycle 与 Oobleck 感知不到慢节点；Greyhound 与 Adaptra 在检测后感知；ResiHP 两者都能感知。方案最终在真实集群状态上执行。" },
  { en: "Every schedule is validated: completeness, dependencies, no overlap, GPU liveness and memory. A green check means the plan is physically executable.", zh: "每个调度都经过校验：完整性、依赖、无重叠、GPU 存活与显存上限。绿色对勾表示方案物理上可执行。" },
  { en: "Orthogonal optimizations are global switches applied to every system: P2P semantics (overlapped or blocking), ReCycle's staggered optimizer, and overlapped gradient reduction.", zh: "与容错无关的正交优化作为全局开关对所有系统同时生效：P2P 语义（重叠/阻塞）、ReCycle 的交错优化器、梯度规约重叠。" },
  { en: "Honest results: in Adaptra's home scenario (a congested link under blocking P2P) Adaptra wins, exactly as its paper predicts.", zh: "结果诚实：在 Adaptra 的主场（阻塞 P2P 下的拥塞链路）Adaptra 获胜，与其论文结论一致。" },
];

const FIDELITY: Record<string, Bi[]> = {
  resihp: [
    { en: "§6.1 Eq. 3/4: power-of-two TP degrees from k_min (memory) to |G'|; keep the top-k GPUs maximizing k·min pᵢ; leftovers become standby.", zh: "§6.1 公式 3/4：在 [k_min, |G'|] 内取 2 的幂次 TP 度，选取使 k·min pᵢ 最大的 top-k GPU，其余作为备用。" },
    { en: "§6.2 layer repartition shared by all DP replicas, seeded by stage capacity and chosen by simulation; stages whose replicas all died are removed.", zh: "§6.2 跨 DP 统一的层重切分，以阶段算力为初值并通过仿真择优；所有副本都宕机的阶段被移除。" },
    { en: "§6.3 Algorithm 1: per-stage progress P with the post-migration update, delta threshold, MemoryFeasible at projected arrival, fail-stop eviction.", zh: "§6.3 算法 1：按阶段统计进度 P 并在迁移后更新，带阈值 δ、预计到达时的显存可行性检查与宕机驱逐。" },
  ],
  greyhound: [
    { en: "S2 solves min max mᵢtᵢ exactly (water-filling); S3 consolidates stragglers into the fewest stage workers (interior first); S4 restarts without slow replicas.", zh: "S2 精确求解 min max mᵢtᵢ（注水法）；S3 将慢卡聚合到最少的阶段（优先中间阶段）；S4 剔除慢副本后重启。" },
    { en: "Static mode reports the best steady-state level; timeline mode follows the ski-rental escalation of Algorithm 1. An oracle variant tunes micro-batches against ground truth.", zh: "静态模式取稳态最优级别；时间线模式遵循算法 1 的租雪板式逐级升级。另有用真值调优的 oracle 版本。" },
  ],
  recycle: [
    { en: "Failure Normalization (Alg. 1) moves failures to later stages via role swaps; rerouting is round-robin with F/B/W of a micro-batch on one peer.", zh: "失效归一化（算法 1）通过角色交换把故障移到靠后的阶段；重路由按轮询，同一微批次的 F/B/W 在同一同伴上执行。" },
    { en: "The MILP of Eqs. 1-6 (decoupled B/W, per-worker no-overlap, activation memory) is solved by CP-SAT or Gurobi with lazy memory constraints, usually to proven optimality.", zh: "公式 1-6 的 MILP（解耦 B/W、单卡无重叠、激活显存）由 CP-SAT 或 Gurobi 求解，显存约束惰性添加，通常可证明最优。" },
  ],
  oobleck: [
    { en: "Templates come from the SOSP'23 artifact's divide and conquer (t₁+t₂+t₃ with bottleneck k*); the port reproduces the upstream planner's unit tests exactly.", zh: "模板来自 SOSP'23 版本的分治算法（t₁+t₂+t₃，瓶颈阶段 k*），移植结果与上游单元测试完全一致。" },
    { en: "Reconfiguration follows engine.py: drop lost units, borrow from the biggest pipeline, merge if needed, redistribute the global batch; abort when a layer has no replica.", zh: "重配置遵循 engine.py：移除丢失单元、从最大流水线借调、必要时合并、重分配全局批次；某层无副本时中止。" },
  ],
  adaptra: [
    { en: "Algorithm 1 (memory-aware warm-up slack) and Algorithm 2 (Eq. 1 slack per link); two-phase list scheduling (forwards to quota, then B > F > W).", zh: "算法 1（显存感知的预热松弛）与算法 2（按公式 1 设置每条链路松弛）；两阶段列表调度（预热只做前向，之后 B > F > W）。" },
    { en: "The decoupled data plane removes head-of-line blocking at a pipelined host-staging cost. The engine reproduces the paper's Fig. 4/5 numbers (390 / 400 / 440 ms).", zh: "解耦数据面消除队头阻塞，并计入流水化的主机中转开销。引擎精确复现论文图 4/5 的数值（390 / 400 / 440 ms）。" },
  ],
};

const EVIDENCE: Bi[] = [
  { en: "Closed forms: 1F1B = (m+p−1)(F+B+W); ZB-H1 = m(F+B+W)+(p−1)(F+B−W), checked for several (p, m).", zh: "闭式解校验：1F1B = (m+p−1)(F+B+W)；ZB-H1 = m(F+B+W)+(p−1)(F+B−W)，多组 (p, m) 验证。" },
  { en: "Adaptra Fig. 4/5: a ZeroBubble order with slack 2 takes 390 ms, 400 ms with a 10 ms link delay and 440 ms with 20 ms: reproduced exactly.", zh: "Adaptra 图 4/5：松弛为 2 的 ZeroBubble 顺序在 0/10/20 ms 链路延迟下分别为 390/400/440 ms，精确复现。" },
  { en: "Oobleck: the template generator matches the upstream Rust unit tests; batch distribution is checked against brute force.", zh: "Oobleck：模板生成与上游 Rust 单元测试一致；批次分配与穷举结果一致。" },
  { en: "Property tests: on random clusters every plan of every system validates, and ResiHP never loses to doing nothing.", zh: "性质测试：在随机集群上所有系统的方案均通过校验，且 ResiHP 从不劣于不做任何处理。" },
  { en: "Shared starting point: on every preset's healthy cluster, all nine systems produce exactly the fault-free throughput (tested).", zh: "同一起点：在每个预设的健康集群上，九个系统的吞吐与无故障参考完全相同（有测试覆盖）。" },
  { en: "Paper trends are regression tests: the gap to Greyhound widens from weak to severe fail-slow (×1.20 → ×1.39 → ×1.49) while ResiHP keeps over 96% of fault-free throughput; ResiHP keeps surviving GPUs of a broken TP group; it alone survives a node crash that hits both replicas of a stage and alone finishes the frequent-crash trace (Table 6); and Adaptra beats ResiHP in its home scenario.", zh: "论文结论作为回归测试：从轻度到重度慢节点，相对 Greyhound 的优势由 ×1.20 增至 ×1.39、×1.49，且 ResiHP 保持 96% 以上的无故障吞吐；TP 组内宕机时保留存活 GPU；整机宕机同时击中某阶段两个副本时只有 ResiHP 能继续训练，频繁宕机序列（表 6）也只有 ResiHP 能跑完；在 Adaptra 的主场它胜过 ResiHP。" },
];

export function Methodology() {
  const { lang, catalog } = useApp();
  const L = (b: Bi) => b[lang];
  if (!catalog) return null;
  return (
    <div className="mx-auto grid max-w-6xl gap-4">
      <Panel title={lang === "zh" ? "公平性协议" : "Fairness protocol"}>
        <ul className="space-y-2 text-sm leading-relaxed text-slate-700 dark:text-slate-200">
          {PRINCIPLES.map((p, i) => <li key={i} className="flex gap-2"><span className="text-sky-400">▸</span>{L(p)}</li>)}
        </ul>
      </Panel>
      <div className="grid gap-4 md:grid-cols-2">
        {catalog.methods.filter((m) => FIDELITY[m.name]).map((m) => (
          <Panel key={m.name} title={<span className="flex items-center gap-2"><span className="h-2.5 w-2.5 rounded-full" style={{ background: methodColor(m.name) }} />{m.label}</span>}>
            <p className="mb-2 text-sm text-slate-600 dark:text-slate-300">{lang === "zh" ? METHOD_ZH[m.name] : m.summary}</p>
            <ul className="space-y-1.5 text-[13px] text-slate-600 dark:text-slate-300">
              {FIDELITY[m.name].map((f, i) => <li key={i} className="flex gap-2"><span className="text-slate-400">•</span>{L(f)}</li>)}
            </ul>
          </Panel>
        ))}
      </div>
      <Panel title={lang === "zh" ? "可信度证据" : "Validation evidence"}>
        <ul className="space-y-2 text-sm text-slate-700 dark:text-slate-200">
          {EVIDENCE.map((e, i) => <li key={i} className="flex gap-2"><span className="text-emerald-400">✓</span>{L(e)}</li>)}
        </ul>
      </Panel>
      <Panel title={lang === "zh" ? "建模假设" : "Modeling assumptions"}>
        <p className="text-sm leading-relaxed text-slate-600 dark:text-slate-300">
          {lang === "zh"
            ? "计算时间由 FLOPs 与可配置的 GEMM/注意力效率给出（含 TP 集合通信）；显存包括 bf16 权重、fp32 梯度、按 DP 切分的 Adam 状态与按序列并行切分的激活；P2P 采用 Megatron scatter/gather 与 ResiHP 的异构 TP 规则；梯度规约默认与反向重叠，仅暴露最后一个桶。时间线模式的检测与恢复开销取自各论文，均可修改。"
            : "Compute time comes from FLOPs and configurable GEMM / attention efficiencies, including TP collectives. Memory counts bf16 weights, fp32 gradients, Adam states sharded across DP, and sequence-parallel activations. P2P follows Megatron's scatter/gather and ResiHP's heterogeneous-TP rule. Gradient reduction overlaps backward by default, leaving the last bucket exposed. Detection and recovery costs in timeline mode come from each paper and are editable."}
        </p>
      </Panel>
    </div>
  );
}
