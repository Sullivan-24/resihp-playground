import { Eraser, Shuffle, Zap } from "lucide-react";
import { useMemo, useState } from "react";
import { severityColor, useT } from "../lib";
import { clearFailures, cycleGpu, gpuFault, gpuNode, randomFailures, setSlowdown, toggleLink, toggleNode, useApp } from "../store";
import { Badge, Button, Panel } from "./ui";

type Gpu = [number, number, number];

export function ClusterEditor() {
  const t = useT();
  const { scenario, setScenario, catalog, results, selected } = useApp();
  const [focus, setFocus] = useState<Gpu | null>(null);
  const [hoverNode, setHoverNode] = useState<number | null>(null);
  const result = results[selected];

  const overlay = useMemo(() => {
    if (!result?.workers) return null;
    const used = new Map<string, number>();
    result.workers.forEach((w) => w.gpus.forEach((g) => used.set(g.join(","), w.tp)));
    return used;
  }, [result]);

  if (!scenario || !catalog) return null;
  const { dp: D, pp: P, tp: T } = scenario.parallel;
  const sq = P >= 16 ? 11 : P >= 8 ? 15 : T >= 8 ? 15 : 22;
  const gap = sq >= 15 ? 3 : 2;
  const medium = catalog.severity.medium ?? 2.6;
  const nodes = Math.ceil((D * P * T) / scenario.hardware.gpus_per_node);
  const counts = {
    slow: scenario.failures.gpus.filter((f) => f.kind === "slow").length,
    stop: scenario.failures.gpus.filter((f) => f.kind === "stop").length,
    links: scenario.failures.links.length,
    nodes: scenario.failures.nodes.length,
  };

  const gpuState = (g: Gpu) => {
    const fault = gpuFault(scenario, ...g);
    const nodeDown = scenario.failures.nodes.includes(gpuNode(scenario, ...g));
    if (nodeDown || fault?.kind === "stop") return { kind: "stop" as const, slowdown: 1 };
    if (fault?.kind === "slow") return { kind: "slow" as const, slowdown: fault.slowdown };
    return { kind: "ok" as const, slowdown: 1 };
  };

  const focusState = focus ? gpuState(focus) : null;
  const focusNode = focus ? gpuNode(scenario, ...focus) : null;

  return (
    <Panel
      title={
        <span className="flex items-center gap-2">
          {t("cluster")}
          <span className="font-mono text-[11px] normal-case tracking-normal text-slate-400">
            {D * P * T} {t("gpuUnit")} · {nodes} {t("nodeUnit")} · TP{T}×DP{D}×PP{P}
          </span>
        </span>
      }
      right={
        <>
          {counts.slow > 0 && <Badge tone="amber">{counts.slow} {t("slow")}</Badge>}
          {counts.stop + counts.nodes > 0 && <Badge tone="red">{counts.stop + counts.nodes * scenario.hardware.gpus_per_node} {t("stopped")}</Badge>}
          {counts.links > 0 && <Badge tone="amber">{counts.links} {t("slowLink")}</Badge>}
          <Button onClick={() => setScenario((s) => randomFailures(s, catalog.severity))} title={t("random")}>
            <Shuffle size={15} />
          </Button>
          <Button onClick={() => setScenario(clearFailures)} title={t("clear")}>
            <Eraser size={15} />
          </Button>
        </>
      }
    >
      <p className="mb-3 text-xs text-slate-500 dark:text-slate-400">{t("clusterHint")}</p>
      <div className="scrollbar-thin overflow-x-auto pb-2">
        <div className="inline-flex flex-col gap-2">
          <div className="flex items-end pl-12">
            {Array.from({ length: P }, (_, s) => (
              <div key={s} className="text-center font-mono text-[10px] text-slate-400" style={{ width: T * (sq + gap) + 8 + (s < P - 1 ? 14 : 0) }}>
                S{s}
              </div>
            ))}
          </div>
          {Array.from({ length: D }, (_, d) => (
            <div key={d} className="flex items-center">
              <div className="w-12 shrink-0 font-mono text-[11px] text-slate-500">DP{d}</div>
              {Array.from({ length: P }, (_, s) => {
                const link = scenario.failures.links.find((l) => l.dp === d && l.stage === s);
                return (
                  <div key={s} className="flex items-center">
                    <div className="flex rounded-md border border-slate-200 bg-slate-50 p-1 dark:border-white/10 dark:bg-white/[0.03]" style={{ gap }}>
                      {Array.from({ length: T }, (_, r) => {
                        const g: Gpu = [d, s, r];
                        const st = gpuState(g);
                        const node = gpuNode(scenario, ...g);
                        const key = g.join(",");
                        const usedTp = overlay?.get(key);
                        const unused = overlay !== null && usedTp === undefined && st.kind !== "stop";
                        const isFocus = focus && focus[0] === d && focus[1] === s && focus[2] === r;
                        const bg = st.kind === "stop" ? "#ef4444" : st.kind === "slow" ? severityColor(st.slowdown) : "#10b981";
                        return (
                          <button
                            key={r}
                            title={`DP${d} · S${s} · TP${r} · node ${node}${st.kind === "slow" ? ` · ${st.slowdown}×` : ""}`}
                            onMouseEnter={() => setHoverNode(node)}
                            onMouseLeave={() => setHoverNode(null)}
                            onClick={() => {
                              setFocus(g);
                              setScenario((x) => cycleGpu(x, d, s, r, medium));
                            }}
                            onContextMenu={(e) => {
                              e.preventDefault();
                              setFocus(g);
                              setScenario((x) => toggleNode(x, node));
                            }}
                            className={`relative grid place-items-center rounded-[3px] text-[8px] font-bold text-white transition hover:scale-110 ${isFocus ? "ring-2 ring-sky-400 ring-offset-1 ring-offset-transparent" : ""} ${hoverNode === node ? "outline outline-1 outline-sky-300/70" : ""}`}
                            style={{
                              width: sq,
                              height: sq,
                              background: unused ? "transparent" : bg,
                              opacity: unused ? 1 : st.kind === "ok" && overlay ? 0.95 : 1,
                              border: unused ? (selected === "resihp" ? "1.5px dashed #22d3ee" : "1.5px solid rgba(148,163,184,.5)") : "none",
                              backgroundImage: unused && selected !== "resihp" ? "repeating-linear-gradient(135deg, rgba(148,163,184,.35) 0 3px, transparent 3px 6px)" : undefined,
                            }}
                          >
                            {st.kind === "stop" && sq >= 15 ? "×" : st.kind === "slow" && sq >= 20 ? st.slowdown.toFixed(1) : ""}
                          </button>
                        );
                      })}
                    </div>
                    {s < P - 1 && (
                      <button
                        onClick={() => setScenario((x) => toggleLink(x, d, s, 40))}
                        title={link ? `+${link.extra_latency_ms} ms` : `${t("slowLink")} S${s}→S${s + 1}`}
                        className="group grid h-5 w-[14px] place-items-center"
                      >
                        <span className={`block h-[3px] w-full rounded-full transition ${link ? "bg-amber-400 shadow-[0_0_8px_rgba(251,191,36,.8)]" : "bg-slate-300 group-hover:bg-sky-400 dark:bg-white/15"}`} />
                      </button>
                    )}
                  </div>
                );
              })}
            </div>
          ))}
        </div>
      </div>

      <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-2 text-[11px] text-slate-500 dark:text-slate-400">
        <Legend color="#10b981" label={t("healthy")} />
        <Legend color={severityColor(2.6)} label={t("slow")} />
        <Legend color="#ef4444" label={t("stopped")} />
        <Legend dashed label={`${t("standby")} (ResiHP)`} />
        <Legend hatch label={t("excluded")} />
        <span className="flex items-center gap-1.5"><span className="h-[3px] w-4 rounded-full bg-amber-400" />{t("slowLink")}</span>
      </div>

      {focus && focusState && (
        <div className="mt-3 flex flex-wrap items-center gap-3 rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs dark:border-white/10 dark:bg-white/[0.03]">
          <span className="font-mono text-slate-600 dark:text-slate-300">
            DP{focus[0]} · S{focus[1]} · TP{focus[2]} · node {focusNode}
          </span>
          <Badge tone={focusState.kind === "stop" ? "red" : focusState.kind === "slow" ? "amber" : "green"}>
            {focusState.kind === "stop" ? t("stopped") : focusState.kind === "slow" ? t("slow") : t("healthy")}
          </Badge>
          {focusState.kind === "slow" && (
            <span className="flex items-center gap-2">
              {t("severity")}
              <input
                type="range"
                min={1.1}
                max={6}
                step={0.1}
                value={focusState.slowdown}
                onChange={(e) => setScenario((x) => setSlowdown(x, focus[0], focus[1], focus[2], Number(e.target.value)))}
                className="accent-amber-400"
              />
              <span className="w-10 font-mono">{focusState.slowdown.toFixed(1)}×</span>
              {Object.entries(catalog.severity).map(([name, v]) => (
                <button key={name} onClick={() => setScenario((x) => setSlowdown(x, focus[0], focus[1], focus[2], v))} className="rounded bg-amber-400/15 px-1.5 py-0.5 text-amber-700 dark:text-amber-300">
                  {name[0].toUpperCase()}
                </button>
              ))}
            </span>
          )}
          <Button onClick={() => focusNode !== null && setScenario((x) => toggleNode(x, focusNode))} className="ml-auto text-xs">
            <Zap size={14} /> {scenario.failures.nodes.includes(focusNode ?? -1) ? `node ${focusNode} ↺` : `crash node ${focusNode}`}
          </Button>
        </div>
      )}
    </Panel>
  );
}

function Legend({ color, label, dashed, hatch }: { color?: string; label: string; dashed?: boolean; hatch?: boolean }) {
  return (
    <span className="flex items-center gap-1.5">
      <span
        className="inline-block h-3 w-3 rounded-[3px]"
        style={{
          background: color ?? "transparent",
          border: dashed ? "1.5px dashed #22d3ee" : hatch ? "1.5px solid rgba(148,163,184,.5)" : "none",
          backgroundImage: hatch ? "repeating-linear-gradient(135deg, rgba(148,163,184,.35) 0 3px, transparent 3px 6px)" : undefined,
        }}
      />
      {label}
    </span>
  );
}
