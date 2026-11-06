import { Loader2, Play } from "lucide-react";
import { METHOD_ZH, PRESET_ZH } from "../i18n";
import { methodColor, useT } from "../lib";
import { useApp } from "../store";
import type { ParallelSpec } from "../types";
import { Button, Field, NumberInput, Segmented, Select, Toggle } from "./ui";

export function ScenarioPanel() {
  const t = useT();
  const { catalog, scenario, presetId, loadPreset, setScenario, methods, toggleMethod, run, running, lang } = useApp();
  if (!catalog || !scenario) return null;
  const p = scenario.parallel;
  const scaleName = Object.entries(catalog.scales).find(([, s]) => s.tp === p.tp && s.dp === p.dp && s.pp === p.pp)?.[0] ?? "custom";
  const isExplicit = scenario.custom_costs !== null;

  const setParallel = (update: Partial<ParallelSpec>) =>
    setScenario((s) => {
      s.parallel = { ...s.parallel, ...update };
      const { dp, pp, tp } = s.parallel;
      s.failures.gpus = s.failures.gpus.filter((f) => f.dp < dp && f.pp < pp && f.tp < tp);
      s.failures.links = s.failures.links.filter((l) => l.dp < dp && l.stage < pp - 1);
      const nodes = Math.ceil((dp * pp * tp) / s.hardware.gpus_per_node);
      s.failures.nodes = s.failures.nodes.filter((n) => n < nodes);
      return s;
    });

  return (
    <aside className="order-last flex flex-col gap-4 md:order-none">
      <section className="panel p-4">
        <h2 className="panel-title mb-3">{t("presets")}</h2>
        <div className="scrollbar-thin grid max-h-[340px] gap-1.5 overflow-y-auto pr-1">
          {catalog.presets.map((preset) => {
            const text = lang === "zh" ? PRESET_ZH[preset.id] ?? preset : preset;
            return (
              <button
                key={preset.id}
                onClick={() => loadPreset(preset.id)}
                title={text.description}
                className={`rounded-lg border px-3 py-2 text-left text-sm transition ${
                  presetId === preset.id
                    ? "border-sky-400/60 bg-sky-50 text-sky-900 dark:bg-sky-400/10 dark:text-sky-100"
                    : "border-transparent text-slate-600 hover:border-slate-200 hover:bg-slate-50 dark:text-slate-300 dark:hover:border-white/10 dark:hover:bg-white/5"
                }`}
              >
                <div className="font-medium">{text.title}</div>
                <div className="mt-0.5 line-clamp-2 text-[11px] leading-snug text-slate-500 dark:text-slate-400">{text.description}</div>
              </button>
            );
          })}
        </div>
      </section>

      <section className="panel space-y-3 p-4">
        <Field label={t("costMode")}>
          <Segmented
            value={isExplicit ? "explicit" : "analytic"}
            options={[
              { value: "analytic", label: t("analytic") },
              { value: "explicit", label: t("explicit") },
            ]}
            onChange={(v) =>
              setScenario((s) => {
                s.custom_costs = v === "explicit" ? { f_ms: 10, b_ms: 10, w_ms: 10, p2p_ms: 1, sync_ms: 0 } : null;
                return s;
              })
            }
          />
        </Field>
        {isExplicit && scenario.custom_costs ? (
          <div className="grid grid-cols-4 gap-2">
            {(["f_ms", "b_ms", "w_ms", "p2p_ms"] as const).map((k) => (
              <Field key={k} label={k.replace("_ms", "").toUpperCase()}>
                <NumberInput value={scenario.custom_costs![k]} min={0} step={1} onChange={(v) => setScenario((s) => ({ ...s, custom_costs: { ...s.custom_costs!, [k]: v } }))} />
              </Field>
            ))}
          </div>
        ) : (
          <div className="grid grid-cols-2 gap-2">
            <Field label={t("model")}>
              <Select
                value={scenario.model.name}
                options={Object.keys(catalog.models).map((k) => ({ value: k, label: k }))}
                onChange={(name) => setScenario((s) => ({ ...s, model: { ...catalog.models[name], seq_len: s.model.seq_len, micro_batch_size: s.model.micro_batch_size } }))}
              />
            </Field>
            <Field label={t("hardware")}>
              <Select value={scenario.hardware.name} options={Object.keys(catalog.hardware).map((k) => ({ value: k, label: k }))} onChange={(name) => setScenario((s) => ({ ...s, hardware: catalog.hardware[name] }))} />
            </Field>
            <Field label={t("seqLen")}>
              <Select
                value={scenario.model.seq_len}
                options={[2048, 4096, 8192, 16384, 32768].map((v) => ({ value: v, label: `${v / 1024}K` }))}
                onChange={(v) => setScenario((s) => ({ ...s, model: { ...s.model, seq_len: v } }))}
              />
            </Field>
            <Field label={t("schedule")}>
              <Select
                value={p.schedule}
                title={t("scheduleHint")}
                options={[
                  { value: "zbh1", label: t("splitBackward") },
                  { value: "1f1b", label: t("fusedBackward") },
                ]}
                onChange={(v) => setParallel({ schedule: v })}
              />
            </Field>
          </div>
        )}
        <Field label={t("scale")}>
          <Select
            value={scaleName}
            options={[...Object.keys(catalog.scales).map((k) => ({ value: k, label: k })), ...(scaleName === "custom" ? [{ value: "custom", label: "custom" }] : [])]}
            onChange={(name) => name !== "custom" && setParallel(catalog.scales[name])}
          />
        </Field>
        <div className="grid grid-cols-4 gap-2">
          <Field label="TP">
            <Select value={p.tp} options={[1, 2, 4, 8].map((v) => ({ value: v, label: String(v) }))} onChange={(v) => setParallel({ tp: v })} />
          </Field>
          <Field label="DP">
            <NumberInput value={p.dp} min={1} max={8} onChange={(v) => setParallel({ dp: Math.max(1, Math.min(8, Math.round(v))) })} />
          </Field>
          <Field label="PP">
            <NumberInput value={p.pp} min={1} max={32} onChange={(v) => setParallel({ pp: Math.max(1, Math.min(Math.min(32, scenario.model.num_layers), Math.round(v))) })} />
          </Field>
          <Field label={t("microbatches")}>
            <NumberInput value={p.microbatches_per_replica} min={1} max={128} onChange={(v) => setParallel({ microbatches_per_replica: Math.max(1, Math.min(128, Math.round(v))) })} />
          </Field>
        </div>
      </section>

      <section className="panel space-y-3 p-4">
        <h2 className="panel-title">{t("options")}</h2>
        <Field label={t("comm")}>
          <Segmented
            value={scenario.options.comm_semantics}
            options={[
              { value: "overlapped", label: t("overlapped") },
              { value: "blocking", label: t("blocking") },
            ]}
            onChange={(v) => setScenario((s) => ({ ...s, options: { ...s.options, comm_semantics: v } }))}
          />
        </Field>
        <Field label={t("failureUnit")}>
          <Segmented
            value={scenario.options.failure_unit}
            options={[
              { value: "tp_group", label: t("tpGroup") },
              { value: "node", label: t("node") },
            ]}
            onChange={(v) => setScenario((s) => ({ ...s, options: { ...s.options, failure_unit: v } }))}
          />
        </Field>
        <Toggle checked={scenario.options.staggered_optimizer} label={t("staggered")} onChange={(v) => setScenario((s) => ({ ...s, options: { ...s.options, staggered_optimizer: v } }))} />
        <Field label={t("solverLimit")}>
          <NumberInput value={scenario.options.solver_time_limit_s} min={1} max={60} onChange={(v) => setScenario((s) => ({ ...s, options: { ...s.options, solver_time_limit_s: Math.max(1, Math.min(60, v)) } }))} />
        </Field>
      </section>

      <section className="panel p-4">
        <h2 className="panel-title mb-2">{t("methods")}</h2>
        <div className="space-y-1">
          {catalog.methods.map((m) => (
            <label key={m.name} className="flex cursor-pointer items-start gap-2 rounded-md px-1.5 py-1 hover:bg-slate-50 dark:hover:bg-white/5" title={lang === "zh" ? METHOD_ZH[m.name] : m.summary}>
              <input type="checkbox" className="mt-0.5 accent-sky-500" checked={methods.includes(m.name)} onChange={() => toggleMethod(m.name)} />
              <span className="mt-1 h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: methodColor(m.name) }} />
              <span className="text-sm text-slate-700 dark:text-slate-200">{m.label}</span>
            </label>
          ))}
        </div>
      </section>

      <Button variant="primary" onClick={run} disabled={running} className="sticky bottom-4 py-2.5 text-base">
        {running ? <Loader2 size={18} className="animate-spin" /> : <Play size={18} />}
        {running ? t("running") : t("run")}
      </Button>
    </aside>
  );
}
