import { Loader2, Play, Plus, Trash2 } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { PRESET_ZH, type TKey } from "../i18n";
import { fmt, methodColor, useT } from "../lib";
import { timelineKey, useApp } from "../store";
import { tr } from "../translate";
import type { EventKind, TraceEvent } from "../types";
import { EChart } from "./EChart";
import { Badge, Button, Field, NumberInput, Panel, Segmented, Select } from "./ui";

const KINDS: EventKind[] = ["slow", "stop", "recover", "link", "link_recover", "node_stop"];
const KIND_COLOR: Record<EventKind, string> = {
  slow: "#f59e0b",
  stop: "#ef4444",
  recover: "#10b981",
  link: "#eab308",
  link_recover: "#22c55e",
  node_stop: "#e11d48",
};

type View = "time" | "iteration" | "progress";

function target(e: TraceEvent): string {
  if (e.kind === "node_stop") return `node ${e.node}`;
  if (e.kind === "link" || e.kind === "link_recover") return `DP${e.dp} S${e.stage}→S${e.stage + 1}`;
  return `DP${e.dp}·S${e.pp}·TP${e.tp}`;
}

export function TimelineView() {
  const t = useT();
  const { catalog, timeline, setTimeline, loadTimelinePreset, runTimeline, timelineRunning, timelineResults, timelineKey: runKey, scenario, methods, theme, lang } = useApp();
  const [view, setView] = useState<View>("time");

  useEffect(() => {
    const s = useApp.getState();
    if (s.timeline && !s.timelineResults && !s.timelineRunning) void s.runTimeline();
  }, []);

  const option = useMemo(() => {
    if (!timelineResults || !timeline) return null;
    const x = (p: [number, number, number, number]) => (view === "iteration" ? p[0] : p[1]);
    const y = (p: [number, number, number, number]) => (view === "progress" ? p[3] / 1000 : p[2]);
    const series: object[] = [];
    for (const r of timelineResults) {
      const color = methodColor(r.method);
      const last = r.points[r.points.length - 1];
      series.push({
        name: r.label,
        type: "line",
        step: view === "progress" ? undefined : "end",
        showSymbol: false,
        emphasis: { focus: "series" },
        z: r.method === "resihp" ? 5 : 2,
        lineStyle: { width: r.method === "resihp" ? 2.6 : 1.4, color, type: r.method === "fault_free" ? "dashed" : "solid" },
        itemStyle: { color },
        data: r.points.map((p) => [x(p), y(p)]),
        markPoint:
          r.abortedAt !== null && last
            ? { symbol: "pin", symbolSize: 34, itemStyle: { color: "#ef4444" }, label: { formatter: "✕", fontSize: 12 }, data: [{ coord: [view === "iteration" ? last[0] : r.abortedAt, view === "progress" ? last[3] / 1000 : 0] }] }
            : undefined,
      });
      if (view !== "iteration" && r.method !== "fault_free" && r.notes.length) {
        series.push({
          name: r.label,
          type: "scatter",
          symbol: "diamond",
          symbolSize: 9,
          z: 6,
          itemStyle: { color, borderColor: theme === "dark" ? "#0b1020" : "#fff", borderWidth: 1 },
          tooltip: { trigger: "item", formatter: (p: { data: [number, number, string] }) => `<b>${r.label}</b><br/>${tr(p.data[2], lang)}` },
          data: r.notes.map(([time, text]) => {
            const point = r.points.find((p) => p[1] >= time) ?? last;
            return [time, point ? y(point) : 0, text];
          }),
        });
      }
    }
    if (view === "iteration") {
      series.push({
        name: "events",
        type: "line",
        data: [],
        silent: true,
        markLine: {
          symbol: "none",
          animation: false,
          data: timeline.events.map((e) => ({
            xAxis: e.iteration,
            lineStyle: { color: KIND_COLOR[e.kind], type: "dashed", width: 1 },
            label: { formatter: `${t(`ev_${e.kind}` as TKey)}\n${target(e)}`, color: KIND_COLOR[e.kind], fontSize: 10, position: "insideEndTop" },
          })),
        },
      });
    }
    const unit = view === "progress" ? `k ${t("samples")}` : t("samplesPerSec");
    return {
      grid: { left: 62, right: 24, top: 40, bottom: 74 },
      legend: { top: 4, textStyle: { fontSize: 11 }, type: "scroll", data: timelineResults.map((r) => r.label) },
      tooltip: { trigger: "axis", valueFormatter: (v: number) => `${fmt(v, 2)} ${unit}` },
      dataZoom: [{ type: "inside" }, { type: "slider", height: 14, bottom: 6 }],
      xAxis: { type: "value", name: view === "iteration" ? t("iterationAxis") : t("timeAxis"), nameLocation: "middle", nameGap: 24, splitLine: { show: false } },
      yAxis: { type: "value", name: view === "progress" ? t("samplesTrained") : t("samplesPerSec"), nameLocation: "middle", nameGap: 42, splitLine: { lineStyle: { opacity: 0.15 } } },
      series,
    };
  }, [timelineResults, timeline, view, t, theme, lang]);

  if (!catalog || !timeline) return null;
  const par = timeline.scenario.parallel;
  const stale = runKey !== null && runKey !== timelineKey(timeline, methods);
  const update = (i: number, patch: Partial<TraceEvent>) => setTimeline((tl) => ({ ...tl, events: tl.events.map((e, j) => (j === i ? { ...e, ...patch } : e)) }));
  const range = (prefix: string, n: number) => Array.from({ length: n }, (_, i) => ({ value: i, label: `${prefix}${i}` }));
  const nodes = Math.ceil((par.dp * par.pp * par.tp) / timeline.scenario.hardware.gpus_per_node);
  const ours = timelineResults?.find((r) => r.method === "resihp");
  const ordered = [...(timelineResults ?? [])].sort((a, b) => {
    const aborted = Number(a.abortedAt !== null) - Number(b.abortedAt !== null);
    if (aborted !== 0) return aborted;
    return a.abortedAt !== null ? b.totalSamples - a.totalSamples : b.averageThroughput - a.averageThroughput;
  });

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-[360px_minmax(0,1fr)] 2xl:grid-cols-[400px_minmax(0,1fr)]">
      <div className="space-y-4">
        <Panel title={t("presets")}>
          <div className="grid gap-1.5">
            {catalog.timelinePresets.map((p) => {
              const text = lang === "zh" ? PRESET_ZH[p.id] ?? p : p;
              return (
                <button key={p.id} onClick={() => loadTimelinePreset(p.id)} className="rounded-lg border border-transparent px-3 py-2 text-left text-sm text-slate-600 hover:border-slate-200 hover:bg-slate-50 dark:text-slate-300 dark:hover:border-white/10 dark:hover:bg-white/5">
                  <div className="font-medium">{text.title}</div>
                  <div className="text-[11px] text-slate-500">{text.description}</div>
                </button>
              );
            })}
          </div>
          {scenario && (
            <Button
              variant="outline"
              className="mt-3 w-full text-xs"
              title={`${scenario.model.name} · TP${scenario.parallel.tp}×DP${scenario.parallel.dp}×PP${scenario.parallel.pp}`}
              onClick={() =>
                setTimeline((tl) => ({
                  ...tl,
                  scenario: { ...scenario, failures: { gpus: [], links: [], nodes: [] } },
                  events: tl.events.filter((e) => e.dp < scenario.parallel.dp && e.pp < scenario.parallel.pp && e.tp < scenario.parallel.tp && e.stage < Math.max(1, scenario.parallel.pp - 1)),
                }))
              }
            >
              ⤵ {t("useScheduleJob")} <span className="font-mono text-[10px] text-slate-400">{scenario.model.name} · {scenario.parallel.tp}×{scenario.parallel.dp}×{scenario.parallel.pp}</span>
            </Button>
          )}
        </Panel>
        <Panel
          title={t("events")}
          right={
            <Button
              className="text-xs"
              onClick={() =>
                setTimeline((tl) => ({
                  ...tl,
                  events: [...tl.events, { iteration: Math.round(tl.iterations / 2), kind: "slow" as EventKind, dp: 0, pp: 0, tp: 0, slowdown: catalog.severity.medium ?? 2.6, stage: 0, extra_latency_ms: 40, node: 0 }].sort((a, b) => a.iteration - b.iteration),
                }))
              }
            >
              <Plus size={14} /> {t("addEvent")}
            </Button>
          }
        >
          <div className="mb-3 flex items-center justify-between gap-3">
            <span className="text-xs text-slate-500">
              <span className="font-mono text-slate-700 dark:text-slate-200">{timeline.scenario.model.name}</span> · TP{par.tp}×DP{par.dp}×PP{par.pp}
            </span>
            <div className="w-28">
              <Field label={t("iterations")}>
                <NumberInput small value={timeline.iterations} min={10} max={5000} onChange={(v) => setTimeline((tl) => ({ ...tl, iterations: Math.max(10, Math.min(5000, Math.round(v))) }))} />
              </Field>
            </div>
          </div>
          <div className="space-y-1.5">
            {timeline.events.map((e, i) => (
              <div key={i} className="rounded-lg border border-slate-200 py-1.5 pl-2.5 pr-1.5 dark:border-white/5" style={{ boxShadow: `inset 3px 0 0 ${KIND_COLOR[e.kind]}` }}>
                <div className="grid grid-cols-[46px_minmax(0,1fr)_repeat(3,48px)_20px] items-center gap-1">
                  <NumberInput small title="iteration" value={e.iteration} min={0} max={timeline.iterations} onChange={(v) => update(i, { iteration: Math.max(0, Math.round(v)) })} />
                  <Select small title={t(`ev_${e.kind}` as TKey)} value={e.kind} options={KINDS.map((k) => ({ value: k, label: t(`evs_${k}` as TKey) }))} onChange={(k) => update(i, { kind: k })} />
                  {(e.kind === "slow" || e.kind === "stop" || e.kind === "recover") && (
                    <>
                      <Select small value={e.dp} options={range("DP", par.dp)} onChange={(v) => update(i, { dp: v })} />
                      <Select small value={e.pp} options={range("S", par.pp)} onChange={(v) => update(i, { pp: v })} />
                      <Select small value={e.tp} options={range("TP", par.tp)} onChange={(v) => update(i, { tp: v })} />
                    </>
                  )}
                  {(e.kind === "link" || e.kind === "link_recover") && (
                    <>
                      <Select small value={e.dp} options={range("DP", par.dp)} onChange={(v) => update(i, { dp: v })} />
                      <Select small value={e.stage} options={Array.from({ length: Math.max(1, par.pp - 1) }, (_, s) => ({ value: s, label: `S${s}→${s + 1}` }))} onChange={(v) => update(i, { stage: v })} />
                      {e.kind === "link" ? <NumberInput small title={t("latency")} value={e.extra_latency_ms} min={0} onChange={(v) => update(i, { extra_latency_ms: Math.max(0, v) })} /> : <span />}
                    </>
                  )}
                  {e.kind === "node_stop" && (
                    <>
                      <Select small value={e.node} options={range("node ", nodes)} onChange={(v) => update(i, { node: v })} />
                      <span />
                      <span />
                    </>
                  )}
                  <button title={t("remove")} onClick={() => setTimeline((tl) => ({ ...tl, events: tl.events.filter((_, j) => j !== i) }))} className="grid place-items-center rounded p-0.5 text-slate-400 hover:bg-rose-500/10 hover:text-rose-500">
                    <Trash2 size={13} />
                  </button>
                </div>
                {e.kind === "slow" && (
                  <div className="mt-1 flex items-center gap-2 pl-[50px] pr-6">
                    <input type="range" min={1.1} max={6} step={0.1} value={e.slowdown} className="h-1 flex-1 accent-amber-400" onChange={(x) => update(i, { slowdown: Number(x.target.value) })} />
                    <span className="w-10 text-right font-mono text-[11px] text-amber-500">{e.slowdown.toFixed(1)}×</span>
                  </div>
                )}
              </div>
            ))}
          </div>
          <Button variant="primary" onClick={runTimeline} disabled={timelineRunning} className="mt-4 w-full py-2">
            {timelineRunning ? <Loader2 size={16} className="animate-spin" /> : <Play size={16} />} {t("runTimeline")}
          </Button>
        </Panel>
      </div>
      <div className="min-w-0 space-y-4">
        <Panel
          title={t("timelineTab")}
          right={
            <>
              {stale && <Badge tone="amber">{t("staleTrace")}</Badge>}
              {timelineRunning && <Loader2 size={15} className="animate-spin text-sky-400" />}
              <div className="w-[22rem]">
                <Segmented
                  value={view}
                  options={[
                    { value: "time", label: t("throughputVsTime") },
                    { value: "iteration", label: t("throughputVsIter") },
                    { value: "progress", label: t("progressVsTime") },
                  ]}
                  onChange={setView}
                />
              </div>
            </>
          }
        >
          {option ? <EChart option={option} height={440} /> : <div className="grid h-[440px] place-items-center text-sm text-slate-400">{timelineRunning ? <Loader2 className="animate-spin" /> : `${t("runTimeline")} →`}</div>}
          <p className="mt-2 text-[11px] leading-relaxed text-slate-500">{t("timelineHint")}</p>
        </Panel>
        {timelineResults && (
          <Panel title={t("average")}>
            <div className="grid gap-2 sm:grid-cols-2 xl:grid-cols-3">
              {ordered.map((r) => {
                const ratio = ours && ours.abortedAt === null && r.abortedAt === null && r.method !== "resihp" && r.averageThroughput > 0 ? ours.averageThroughput / r.averageThroughput : null;
                return (
                  <div key={r.method} className="rounded-xl border border-slate-200 p-3 dark:border-white/5" style={{ boxShadow: r.method === "resihp" ? "inset 3px 0 0 #22d3ee" : undefined }}>
                    <div className="flex items-center gap-2 text-sm">
                      <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: methodColor(r.method) }} />
                      <span className="truncate font-medium text-slate-800 dark:text-slate-100">{r.label}</span>
                      <span className="ml-auto flex shrink-0 gap-1">
                        {r.abortedAt !== null && <Badge tone="red">{t("aborted")}</Badge>}
                        {ratio !== null && r.method !== "fault_free" && <Badge tone={ratio >= 1 ? "sky" : "amber"} title={t("vsOurs")}>×{fmt(ratio, 2)}</Badge>}
                      </span>
                    </div>
                    <div className="mt-1 font-mono text-lg font-semibold text-slate-900 dark:text-white">
                      {fmt(r.averageThroughput, 2)} <span className="text-xs font-normal text-slate-400">{t("samplesPerSec")}</span>
                    </div>
                    <div className="font-mono text-[11px] text-slate-500">
                      {fmt(r.totalSamples / 1000, 1)}k {t("samples")} · {fmt(r.totalTimeS, 0)} s · {r.points.length} it
                    </div>
                  </div>
                );
              })}
            </div>
          </Panel>
        )}
      </div>
    </div>
  );
}
