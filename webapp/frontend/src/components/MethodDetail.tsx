import { Brain, Eye, ListChecks } from "lucide-react";
import { useMemo } from "react";
import { METHOD_ZH } from "../i18n";
import { fmt, fmtMs, methodColor, pct, pipelineColor, useT } from "../lib";
import { KNOWLEDGE_ZH, tr } from "../translate";
import { useApp } from "../store";
import type { MethodResult } from "../types";
import { EChart } from "./EChart";
import { Badge } from "./ui";

export function MethodDetail({ result }: { result: MethodResult }) {
  const t = useT();
  const lang = useApp((s) => s.lang);
  const m = result.metrics;

  const memoryOption = useMemo(() => {
    if (!result.memory || !result.workers || !m) return null;
    const series = result.workers.map((w) => ({
      name: `DP${w.pipeline}·S${w.stage}`,
      type: "line",
      step: "end",
      showSymbol: false,
      lineStyle: { width: 1.2, color: pipelineColor(w.pipeline), opacity: 0.85 },
      data: (result.memory![String(w.id)] ?? []).map(([time, gb]) => [time, gb]),
    }));
    const capacity = {
      name: "HBM",
      type: "line",
      data: [[0, m.capacity_gb], [result.makespan ?? 1, m.capacity_gb]],
      lineStyle: { type: "dashed", color: "#ef4444", width: 1.2 },
      showSymbol: false,
      silent: true,
      endLabel: { show: true, formatter: `${t("usableHbm")} ${fmt(m.capacity_gb, 0)} GB`, color: "#ef4444", fontSize: 10, offset: [-112, -10] },
    };
    return {
      grid: { left: 40, right: 16, top: 24, bottom: 36 },
      tooltip: { trigger: "axis", valueFormatter: (v: number) => `${fmt(v, 1)} GB` },
      xAxis: { type: "value", name: t("timeMs"), nameLocation: "middle", nameGap: 24, splitLine: { show: false }, axisLabel: { fontSize: 10 } },
      yAxis: { type: "value", name: "GB", nameGap: 10, max: Math.ceil((m.capacity_gb * 1.08) / 10) * 10, axisLabel: { fontSize: 10 }, splitLine: { lineStyle: { opacity: 0.15 } } },
      series: [...series, capacity],
    };
  }, [result, m, t]);

  return (
    <div className="grid gap-4 lg:grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)]">
      <div className="space-y-4">
        <div>
          <div className="flex items-center gap-2">
            <span className="h-3 w-3 rounded-full" style={{ background: methodColor(result.method) }} />
            <h3 className="text-lg font-semibold text-slate-900 dark:text-white">{result.label}</h3>
            {result.valid ? <Badge tone="green">{t("valid")}</Badge> : <Badge tone="red">{result.feasible ? t("invalid") : t("infeasible")}</Badge>}
            <span className="ml-auto font-mono text-[11px] text-slate-400" title={t("planTimeTip")}>{t("planTime")} {fmt(result.solveMs, 1)} ms</span>
          </div>
          <p className="mt-1 text-sm leading-relaxed text-slate-600 dark:text-slate-300">{lang === "zh" ? METHOD_ZH[result.method] ?? result.summary : result.summary}</p>
          <p className="mt-2 flex items-start gap-1.5 text-xs text-slate-500 dark:text-slate-400">
            <Eye size={14} className="mt-0.5 shrink-0" /> <span><b>{t("knowledge")}:</b> {lang === "zh" ? KNOWLEDGE_ZH[result.method] ?? result.knowledge : result.knowledge}</span>
          </p>
        </div>
        {m && (
          <div className="grid grid-cols-3 gap-2 sm:grid-cols-4">
            <Stat label={t("throughput")} value={`${fmt(m.throughput, 2)}`} unit={t("samplesPerSec")} accent />
            <Stat label={t("iteration")} value={fmtMs(m.iteration_ms)} />
            <Stat label={t("computeSync")} value={`${fmtMs(m.compute_ms)} / ${fmtMs(m.sync_ms)}`} />
            <Stat label={t("bubble")} value={pct(m.bubble_ratio)} />
            <Stat label={t("peakMem")} value={`${fmt(m.peak_memory_gb, 1)} GB`} unit={`/ ${fmt(m.capacity_gb, 0)} GB`} />
            <Stat label={t("gpus")} value={`${m.gpus_used} / ${m.gpus_total}`} />
            <Stat label={t("migrations")} value={String(m.migrations)} />
            <Stat label={t("tokensPerSec")} value={fmt(m.tokens_per_s, 0)} />
          </div>
        )}
        <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-3 dark:border-white/5 dark:bg-white/[0.02]">
          <h4 className="mb-2 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-500"><Brain size={14} />{t("explain")}</h4>
          {result.decisions.length ? (
            <ol className="space-y-1.5 text-[13px] leading-snug text-slate-700 dark:text-slate-200">
              {result.decisions.map((d, i) => (
                <li key={i} className="flex gap-2">
                  <span className="mt-0.5 font-mono text-[10px] text-slate-400">{String(i + 1).padStart(2, "0")}</span>
                  <span>{tr(d, lang)}</span>
                </li>
              ))}
            </ol>
          ) : (
            <p className="text-sm text-slate-400">—</p>
          )}
          {result.issues.length > 0 && (
            <div className="mt-3 rounded-lg bg-rose-500/10 p-2 text-xs text-rose-600 dark:text-rose-300">
              <div className="mb-1 flex items-center gap-1 font-semibold"><ListChecks size={13} />{t("validationIssues")}</div>
              {result.issues.map((x, i) => <div key={i}>{tr(x, lang)}</div>)}
            </div>
          )}
        </div>
      </div>
      <div>
        <h4 className="mb-1 text-xs font-semibold uppercase tracking-wider text-slate-500">{t("memory")}</h4>
        {memoryOption ? <EChart option={memoryOption} height={300} /> : <p className="text-sm text-slate-400">—</p>}
      </div>
    </div>
  );
}

function Stat({ label, value, unit, accent }: { label: string; value: string; unit?: string; accent?: boolean }) {
  return (
    <div className={`rounded-xl border px-3 py-2 ${accent ? "border-cyan-400/40 bg-cyan-400/[0.06]" : "border-slate-200 dark:border-white/5"}`}>
      <div className="text-[10px] font-medium uppercase tracking-wider text-slate-400">{label}</div>
      <div className="mt-0.5 font-mono text-sm font-semibold text-slate-900 dark:text-white">{value}</div>
      {unit && <div className="text-[10px] text-slate-400">{unit}</div>}
    </div>
  );
}
