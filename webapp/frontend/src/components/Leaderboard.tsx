import { AlertTriangle, CheckCircle2, GitCompare, Loader2, XCircle } from "lucide-react";
import { fmt, fmtMs, methodColor, pct, useT } from "../lib";
import { scenarioKey, useApp } from "../store";
import { SOLVER_STATUS_ZH, tr } from "../translate";
import { Badge, Panel } from "./ui";

export function Leaderboard() {
  const t = useT();
  const { order, results, running, selected, select, compare, setCompare, scenario, runKey, lang } = useApp();
  if (order.length === 0) return null;
  const stale = runKey !== null && runKey !== scenarioKey(scenario);
  const ours = results.resihp?.metrics?.throughput;
  const best = Math.max(1e-9, ...order.map((n) => results[n]?.metrics?.throughput ?? 0));
  const ranked = [...order].sort((a, b) => {
    const ra = results[a];
    const rb = results[b];
    if (!ra || !rb) return ra ? -1 : rb ? 1 : 0;
    return (rb.metrics?.throughput ?? -1) - (ra.metrics?.throughput ?? -1);
  });

  return (
    <Panel
      title={t("leaderboard")}
      right={
        <>
          {stale && <Badge tone="amber">{t("staleScenario")}</Badge>}
          {running && <Loader2 size={15} className="animate-spin text-sky-400" />}
        </>
      }
    >
      <div className="space-y-1.5">
        {ranked.map((name) => {
          const r = results[name];
          const active = selected === name;
          const color = methodColor(name);
          if (!r) {
            return (
              <div key={name} className="flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm text-slate-400">
                <span className="h-2.5 w-2.5 rounded-full" style={{ background: color }} />
                <span className="w-44 truncate">{name}</span>
                <div className="h-2 flex-1 animate-pulse rounded-full bg-slate-200 dark:bg-white/5" />
                <span className="text-xs">{t("pending")}</span>
              </div>
            );
          }
          const m = r.metrics;
          const reference = name === "fault_free";
          const speedup = ours && m && name !== "resihp" && !reference ? ours / m.throughput : null;
          const retained = ours && m && reference ? ours / m.throughput : null;
          return (
            <div
              key={name}
              onClick={() => r.feasible && select(name)}
              className={`group grid cursor-pointer grid-cols-[minmax(0,13rem)_minmax(0,1fr)_auto] items-center gap-3 rounded-xl border px-3 py-2 transition ${
                active ? "border-sky-400/50 bg-sky-50/70 dark:bg-sky-400/[0.07]" : "border-transparent hover:bg-slate-50 dark:hover:bg-white/[0.03]"
              } ${name === "resihp" ? "shadow-[inset_3px_0_0_#22d3ee]" : ""}`}
            >
              <div className="flex min-w-0 items-center gap-2">
                <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: color }} />
                <span className={`truncate text-sm ${name === "resihp" ? "font-semibold text-slate-900 dark:text-white" : "text-slate-700 dark:text-slate-200"}`}>{r.label}</span>
              </div>
              {m ? (
                <div className="min-w-0">
                  <div className="h-2.5 overflow-hidden rounded-full bg-slate-100 dark:bg-white/5">
                    <div className="h-full rounded-full transition-[width] duration-700" style={{ width: `${(100 * m.throughput) / best}%`, background: `linear-gradient(90deg, ${color}99, ${color})` }} />
                  </div>
                  <div className="mt-1 flex flex-wrap gap-x-3 gap-y-0.5 font-mono text-[10.5px] text-slate-500 dark:text-slate-400">
                    <span title={t("iteration")}>⏱ {fmtMs(m.iteration_ms)}</span>
                    <span title={t("bubble")}>◌ {pct(m.bubble_ratio)}</span>
                    <span title={t("peakMem")}>▣ {fmt(m.peak_memory_gb, 1)}/{fmt(m.capacity_gb, 0)} GB</span>
                    <span title={t("gpus")}>⬚ {m.gpus_used}/{m.gpus_total} GPU</span>
                    {m.migrations > 0 && <span title={t("migrations")}>⇄ {m.migrations}</span>}
                    {r.solver && (
                      <span title={t("solver")}>
                        ∑ {r.solver.backend} {lang === "zh" ? SOLVER_STATUS_ZH[r.solver.status] ?? r.solver.status : r.solver.status}
                        {r.solver.gap !== null && r.solver.gap > 1e-6 ? ` · ${t("gap")} ${pct(r.solver.gap)}` : ""}
                      </span>
                    )}
                  </div>
                </div>
              ) : (
                <div className="flex min-w-0 items-center gap-2 text-xs text-rose-500 dark:text-rose-300">
                  <AlertTriangle size={14} className="shrink-0" />
                  <span className="truncate" title={tr(r.reason ?? "", lang)}>
                    {t("infeasible")}: {tr(r.reason ?? "", lang)}
                  </span>
                </div>
              )}
              <div className="flex items-center gap-2">
                {m && (
                  <div className="text-right">
                    <div className="font-mono text-sm font-semibold text-slate-900 dark:text-white">{fmt(m.throughput, 2)}</div>
                    <div className="text-[10px] text-slate-400">{t("samplesPerSec")}</div>
                  </div>
                )}
                {speedup && (
                  <Badge tone={speedup >= 1 ? "sky" : "amber"} title={t("vsOurs")}>
                    ×{fmt(speedup, 2)}
                  </Badge>
                )}
                {retained && (
                  <Badge tone="slate" title={t("retainedTip")}>
                    {t("retained")} {pct(retained)}
                  </Badge>
                )}
                {r.feasible ? (
                  r.valid ? (
                    <span title={t("valid")}>
                      <CheckCircle2 size={16} className="text-emerald-500" />
                    </span>
                  ) : (
                    <span title={r.issues.join("\n")}>
                      <XCircle size={16} className="text-rose-500" />
                    </span>
                  )
                ) : (
                  <XCircle size={16} className="text-rose-500/60" />
                )}
                {r.feasible && name !== selected && (
                  <button
                    title={t("compareWith")}
                    onClick={(e) => {
                      e.stopPropagation();
                      setCompare(compare === name ? null : name);
                    }}
                    className={`rounded-md p-1 transition ${compare === name ? "bg-violet-500/20 text-violet-400" : "text-slate-400 opacity-0 hover:bg-slate-100 group-hover:opacity-100 dark:hover:bg-white/10"}`}
                  >
                    <GitCompare size={14} />
                  </button>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </Panel>
  );
}
