import { X } from "lucide-react";
import { useEffect } from "react";
import { ClusterEditor } from "./components/ClusterEditor";
import { Gantt } from "./components/Gantt";
import { Header } from "./components/Header";
import { Leaderboard } from "./components/Leaderboard";
import { MethodDetail } from "./components/MethodDetail";
import { Methodology } from "./components/Methodology";
import { ScenarioPanel } from "./components/ScenarioPanel";
import { TimelineView } from "./components/TimelineView";
import { Panel, Select } from "./components/ui";
import { useT } from "./lib";
import { useApp } from "./store";

export default function App() {
  const t = useT();
  const { init, catalog, error, tab, results, selected, select, compare, setCompare, order, theme } = useApp();

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
    init();
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const primary = results[selected];
  const secondary = compare ? results[compare] : null;
  const feasible = order.filter((n) => results[n]?.feasible);

  return (
    <div className="min-h-screen bg-slate-50 bg-grid dark:bg-ink-950">
      <Header />
      {error && (
        <div className="mx-auto mt-3 flex max-w-[1680px] items-start gap-3 rounded-xl border border-rose-400/40 bg-rose-500/10 px-4 py-2 text-sm text-rose-600 dark:text-rose-300">
          <span className="flex-1">{error}</span>
          <button onClick={() => useApp.setState({ error: null })} className="rounded p-0.5 hover:bg-rose-500/20" title="Dismiss">
            <X size={15} />
          </button>
        </div>
      )}
      {!catalog ? (
        <div className="grid h-[70vh] place-items-center text-slate-400">Loading…</div>
      ) : (
        <main className="mx-auto max-w-[1680px] px-5 py-5">
          {tab === "schedule" && (
            <div className="grid gap-5 md:grid-cols-[290px_minmax(0,1fr)] xl:grid-cols-[320px_minmax(0,1fr)]">
              <ScenarioPanel />
              <div className="min-w-0 space-y-5">
                <ClusterEditor />
                <Leaderboard />
                {primary && (
                  <Panel
                    title={t("scheduleTab")}
                    right={
                      <div className="flex items-center gap-2">
                        <div className="w-48">
                          <Select value={selected} options={feasible.map((n) => ({ value: n, label: results[n].label }))} onChange={select} />
                        </div>
                        <span className="text-xs text-slate-400">{t("compareWith")}</span>
                        <div className="w-48">
                          <Select
                            value={compare ?? ""}
                            options={[{ value: "", label: t("none") }, ...feasible.filter((n) => n !== selected).map((n) => ({ value: n, label: results[n].label }))]}
                            onChange={(v) => setCompare(v || null)}
                          />
                        </div>
                      </div>
                    }
                  >
                    {primary.feasible ? <Gantt primary={primary} secondary={secondary} /> : <p className="text-sm text-rose-400">{primary.reason}</p>}
                  </Panel>
                )}
                {primary && (
                  <Panel title={t("explain")}>
                    <MethodDetail result={primary} />
                  </Panel>
                )}
              </div>
            </div>
          )}
          {tab === "timeline" && <TimelineView />}
          {tab === "methodology" && <Methodology />}
        </main>
      )}
      <footer className="mx-auto max-w-[1680px] px-5 pb-8 pt-2 text-center text-[11px] text-slate-400">
        ResiHP: Taming LLM Training Failures with Dynamic Hybrid Parallelism · simulation results only: every number comes from the same validated executor.
      </footer>
    </div>
  );
}
