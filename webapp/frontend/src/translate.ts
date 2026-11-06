import type { Lang } from "./i18n";

type Rule = [RegExp, (...groups: string[]) => string];

const STATUS: Record<string, string> = { optimal: "最优", feasible: "可行", infeasible: "不可行", unknown: "未知", timeout: "超时" };
export const SOLVER_STATUS_ZH = STATUS;
const KIND: Record<string, string> = { slow: "降速", stop: "宕机", recover: "恢复", link: "慢链路", link_recover: "链路恢复", node_stop: "整机宕机" };

const GREYHOUND_NOTE: Rule[] = [
  [/^even split (\[.*\])$/, (a) => `均分 ${a}`],
  [/^per-micro-batch time (\[.*\]) ms -> micro-batches (\[.*\])$/, (t, c) => `每微批次时间 ${t} ms → 微批次 ${c}`],
  [/^stragglers consolidated; micro-batches (\[.*\])$/, (c) => `慢卡已聚合；微批次 ${c}`],
  [/^restart without slow replicas on (\[.*\])$/, (r) => `剔除慢副本后在 ${r} 上重启`],
];

function apply(rules: Rule[], text: string): string | null {
  for (const [re, fn] of rules) {
    const m = re.exec(text);
    if (m) return fn(...m.slice(1));
  }
  return null;
}

const ZH: Rule[] = [
  // ResiHP
  [/^TP: DP(\d+)\/S(\d+) keeps (\d+)\/(\d+) GPUs \(score k\*min p = ([\d.]+), k_min=(\d+)\); standby (\d+)\.$/,
    (d, s, k, n, score, kmin, standby) => `TP：DP${d}/S${s} 保留 ${k}/${n} 张 GPU（得分 k·min p = ${score}，k_min = ${kmin}），${standby} 张备用。`],
  [/^TP: DP(\d+)\/S(\d+) has (\d+) usable GPUs \(< k_min=(\d+)\); worker excluded\.$/,
    (d, s, n, kmin) => `TP：DP${d}/S${s} 仅剩 ${n} 张可用 GPU（少于 k_min = ${kmin}），该 worker 被剔除。`],
  [/^PP: every DP replica of stage\(s\) (.+) failed; the stage is removed and its layers redistributed\.$/,
    (s) => `PP：阶段 ${s} 的所有 DP 副本均已宕机，移除该阶段并重新分配其层。`],
  [/^PP: layer partition (\[.*\]) -> (\[.*\])\.$/, (a, b) => `PP：层切分 ${a} → ${b}。`],
  [/^DP: migrated (\d+) stage workloads \((.+)\)\.$/,
    (n, kinds) => `DP：迁移 ${n} 个阶段负载（${kinds.replace(/(\d+) fail-slow/g, "慢节点 $1 个").replace(/(\d+) fail-stop/g, "宕机 $1 个")}）。`],
  // Shared fail-stop fallbacks
  [/^Fail-stop: checkpoint-restart on DP replicas (\[.*\])\.$/, (r) => `宕机：在 DP 副本 ${r} 上从检查点重启。`],
  [/^Fail-stop: restart from checkpoint on DP replicas (\[.*\]) \((\d+)\/(\d+)\), keeping the global batch\.$/,
    (r, a, b) => `宕机：在 DP 副本 ${r}（${a}/${b}）上从检查点重启，保持全局批次不变。`],
  // Adaptra
  [/^Pipeline (\d+): Algorithm 1 warm-up forwards (\[.*?\])(; slow link detected, decoupled data plane on)?\.$/,
    (p, x, link) => `流水线 ${p}：算法 1 预热前向数 ${x}${link ? "；检测到慢链路，启用解耦数据面" : ""}。`],
  [/^Pipeline (\d+): Eq\. 1 violated on links (\[.*?\]); decoupled data plane on; warm-up forwards (\[.*?\]) \(Algorithm (.+)\)\.$/,
    (p, links, x, alg) => `流水线 ${p}：链路 ${links} 违反公式 1；启用解耦数据面；预热前向数 ${x}（${alg === "2" ? "算法 2" : "算法 1，算法 2 预测更慢"}）。`],
  // ReCycle
  [/^Failure Normalization: failures per stage (\[.*\]); (\d+) role swap\(s\) by P2P parameter copy\.$/,
    (t, n) => `失效归一化：各阶段故障数 ${t}；通过 P2P 参数拷贝完成 ${n} 次角色交换。`],
  [/^Failure Normalization: counts not realizable; failures kept in place\.$/, () => "失效归一化：目标分布不可实现，故障保持原位。"],
  [/^Adaptive Pipelining: (\d+) stage workloads rerouted round-robin to DP peers\.$/, (n) => `自适应流水线：${n} 个阶段负载按轮询重路由到 DP 同伴。`],
  [/^MILP \(([\w-]+)\): (\w+), objective ([\d.]+) ms(?:, gap ([\d.]+)%)?, ([\d.]+) s\.$/,
    (b, st, obj, gap, s) => `MILP（${b}）：${STATUS[st] ?? st}，目标值 ${obj} ms${gap ? `，间隙 ${gap}%` : ""}，耗时 ${s} s。`],
  [/^MILP \(([\w-]+)\): (\w+); using the list-scheduling warm start\.$/, (b, st) => `MILP（${b}）：${STATUS[st] ?? st}；采用列表调度热启动解。`],
  [/^memory constraints added for (\d+) worker\(s\) over (\d+) rounds$/, (n, r) => `为 ${n} 个 worker 惰性添加显存约束（${r} 轮）`],
  [/^memory constraints were still violated when time ran out$/, () => "求解时限用尽时显存约束仍未全部满足"],
  [/^gurobipy unavailable; solved with CP-SAT instead$/, () => "gurobipy 不可用，改用 CP-SAT 求解"],
  [/^Greyhound S2: per-micro-batch time (\[.*\]) ms -> (\[.*\])\.$/, (t, c) => `Greyhound S2：每微批次时间 ${t} ms → 微批次分配 ${c}。`],
  // Greyhound
  [/^(S\d): (.+) \(estimated ([\d.]+) ms\)$/, (lvl, note, ms) => `${lvl}：${apply(GREYHOUND_NOTE, note) ?? note}（预估 ${ms} ms）`],
  [/^Chosen level: (S\d)\.$/, (lvl) => `选定级别：${lvl}。`],
  [/^Oracle tuning: micro-batches (\[.*\]) \(([\d.]+) ms\)\.$/, (c, ms) => `Oracle 调优：微批次 ${c}（${ms} ms）。`],
  // Oobleck
  [/^Templates: (.+)\.$/, (t) => `模板：${t.replace(/(\d+) units -> /g, "$1 个单元 → ")}。`],
  [/^Reconfigure: (\d+)x(\d+) -> pipelines of (\[.*\]) units \(min template (\d+)\)\.$/,
    (d, p, u, m) => `重配置：${d}×${p} → 各流水线单元数 ${u}（最小模板 ${m}）。`],
  [/^Batch distribution: (\[.*\]) micro-batches per pipeline\.$/, (c) => `批次分配：各流水线微批次数 ${c}。`],
  // Abort reasons
  [/^every DP replica lost a GPU; there is no healthy replica to restart on$/, () => "所有 DP 副本均有 GPU 宕机，没有可用于重启的健康副本"],
  [/^every DP replica lost a GPU; (\w+) cannot tolerate fail-stop$/, (m) => `所有 DP 副本均有 GPU 宕机，${m} 无法处理宕机`],
  [/^every DP replica of stage (\d+) failed: no functional peer to reroute to; training aborts$/, (s) => `阶段 ${s} 的所有 DP 副本均已宕机，没有可重路由的同伴，训练中止`],
  [/^no alive replica holds layers (\d+)-(\d+); Oobleck cannot recover$/, (a, b) => `第 ${a}–${b} 层已无存活副本，Oobleck 无法恢复`],
  [/^no pipeline template fits in GPU memory$/, () => "没有能放入显存的流水线模板"],
  [/^reconfiguration failed: (.+)$/, (e) => `重配置失败：${e}`],
  [/^no units left$/, () => "没有剩余单元"],
  [/^no batch distribution matches the global batch$/, () => "没有满足全局批次的批次分配"],
  [/^no stage has a usable worker$/, () => "没有可用的阶段 worker"],
  [/^no layer partition fits in memory$/, () => "没有能放入显存的层切分"],
  // Timeline notes
  [/^fail-stop at iteration (\d+): restart from checkpoint, (\d+) iterations lost$/, (i, n) => `第 ${i} 次迭代宕机：从检查点重启，损失 ${n} 次迭代`],
  [/^fail-stop at iteration (\d+): detected and reconfigured in ([\d.]+) s$/, (i, s) => `第 ${i} 次迭代宕机：检测并重配置耗时 ${s} s`],
  [/^iteration (\d+): (.+) detected; plan updated$/, (i, kinds) => `第 ${i} 次迭代：检测到${kinds.split(", ").map((k) => KIND[k] ?? k).join("、")}，方案已更新`],
  [/^iteration (\d+): training cannot continue \((\w+) has no feasible plan\)$/, (i, m) => `第 ${i} 次迭代：训练无法继续（${m} 没有可行方案）`],
  [/^iteration (\d+): ski-rental escalates to (S\d)$/, (i, lvl) => `第 ${i} 次迭代：租雪板策略升级到 ${lvl}`],
];

/** Translate a backend-generated sentence; unknown text is returned unchanged. */
export function tr(text: string, lang: Lang): string {
  if (lang !== "zh") return text;
  return apply(ZH, text) ?? text;
}

export const KNOWLEDGE_ZH: Record<string, string> = {
  resihp: "宕机（心跳检测）与慢节点（负载感知检测器）",
  greyhound: "检测后感知慢节点（BOCD + 验证）；宕机通过检查点重启处理",
  greyhound_oracle: "完整真值（Greyhound 的上界）",
  recycle: "仅感知宕机；代价在任务启动时测得（感知不到慢节点）",
  recycle_plus: "宕机与慢节点",
  oobleck: "仅感知宕机（感知不到慢节点）",
  oobleck_plus: "宕机与慢节点",
  adaptra: "检测后感知慢节点（测得的阶段时间与链路延迟）；不处理宕机",
  no_mitigation: "无",
  fault_free: "不适用（无故障）",
};
