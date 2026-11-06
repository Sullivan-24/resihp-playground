import { create } from "zustand";
import { fetchCatalog, runTimeline, simulateStream } from "./api";
import type { Lang } from "./i18n";
import type { Catalog, GpuFault, MethodResult, Scenario, TimelineRequest, TimelineResult } from "./types";

export type Tab = "schedule" | "timeline" | "methodology";

interface AppState {
  catalog: Catalog | null;
  error: string | null;
  scenario: Scenario | null;
  presetId: string | null;
  methods: string[];
  results: Record<string, MethodResult>;
  order: string[];
  runKey: string | null;
  running: boolean;
  selected: string;
  compare: string | null;
  lang: Lang;
  theme: "dark" | "light";
  tab: Tab;
  timeline: TimelineRequest | null;
  timelineResults: TimelineResult[] | null;
  timelineRunning: boolean;
  timelineKey: string | null;
  abort: AbortController | null;

  init(): Promise<void>;
  setScenario(update: (s: Scenario) => Scenario): void;
  loadPreset(id: string): void;
  toggleMethod(name: string): void;
  run(): Promise<void>;
  select(name: string): void;
  setCompare(name: string | null): void;
  setLang(lang: Lang): void;
  setTheme(theme: "dark" | "light"): void;
  setTab(tab: Tab): void;
  setTimeline(update: (t: TimelineRequest) => TimelineRequest): void;
  loadTimelinePreset(id: string): void;
  runTimeline(): Promise<void>;
}

const clone = <T,>(x: T): T => structuredClone(x);
let timelineRun = 0;

function encodeShare(scenario: Scenario): string {
  const json = JSON.stringify(scenario);
  return btoa(unescape(encodeURIComponent(json))).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function decodeShare(token: string): Scenario | null {
  try {
    const b64 = token.replace(/-/g, "+").replace(/_/g, "/");
    return JSON.parse(decodeURIComponent(escape(atob(b64))));
  } catch {
    return null;
  }
}

export function shareUrl(scenario: Scenario): string {
  const url = new URL(window.location.href);
  url.hash = `s=${encodeShare(scenario)}`;
  return url.toString();
}

export const scenarioKey = (s: Scenario | null) => (s ? JSON.stringify(s) : "");
export const timelineKey = (t: TimelineRequest | null, methods: string[]) => (t ? JSON.stringify([t, methods]) : "");

export const useApp = create<AppState>((set, get) => ({
  catalog: null,
  error: null,
  scenario: null,
  presetId: null,
  methods: [],
  results: {},
  order: [],
  runKey: null,
  running: false,
  selected: "resihp",
  compare: null,
  lang: (localStorage.getItem("lang") as Lang) || (navigator.language.startsWith("zh") ? "zh" : "en"),
  theme: (localStorage.getItem("theme") as "dark" | "light") || "dark",
  tab: "schedule",
  timeline: null,
  timelineResults: null,
  timelineRunning: false,
  timelineKey: null,
  abort: null,

  async init() {
    try {
      const catalog = await fetchCatalog();
      const shared = window.location.hash.startsWith("#s=") ? decodeShare(window.location.hash.slice(3)) : null;
      const firstPreset = catalog.presets.find((p) => p.id === "mixed") ?? catalog.presets[0];
      set({
        catalog,
        scenario: shared ?? clone(firstPreset.scenario),
        presetId: shared ? null : firstPreset.id,
        methods: catalog.methods.filter((m) => m.default).map((m) => m.name),
        timeline: clone(catalog.timelinePresets[0].request),
      });
      await get().run();
    } catch (e) {
      set({ error: String(e) });
    }
  },

  setScenario(update) {
    const s = get().scenario;
    if (!s) return;
    set({ scenario: update(clone(s)), presetId: null });
  },

  loadPreset(id) {
    const preset = get().catalog?.presets.find((p) => p.id === id);
    if (preset) set({ scenario: clone(preset.scenario), presetId: id });
  },

  toggleMethod(name) {
    const methods = get().methods;
    set({ methods: methods.includes(name) ? methods.filter((m) => m !== name) : [...methods, name] });
  },

  async run() {
    const { scenario, methods, abort } = get();
    if (!scenario || methods.length === 0) return;
    abort?.abort();
    const controller = new AbortController();
    set({ running: true, results: {}, order: methods, runKey: scenarioKey(scenario), abort: controller, error: null });
    try {
      await simulateStream(scenario, methods, (event) => {
        if (event.type === "result") {
          set((state) => ({ results: { ...state.results, [event.result.method]: event.result } }));
        }
      }, controller.signal);
    } catch (e) {
      if ((e as Error).name !== "AbortError") set({ error: String(e) });
    } finally {
      if (get().abort === controller) set({ running: false, abort: null });
    }
  },

  select(name) {
    set({ selected: name, compare: get().compare === name ? null : get().compare });
  },
  setCompare(name) {
    set({ compare: name });
  },
  setLang(lang) {
    localStorage.setItem("lang", lang);
    set({ lang });
  },
  setTheme(theme) {
    localStorage.setItem("theme", theme);
    document.documentElement.classList.toggle("dark", theme === "dark");
    set({ theme });
  },
  setTab(tab) {
    set({ tab });
  },
  setTimeline(update) {
    const t = get().timeline;
    if (t) set({ timeline: update(clone(t)) });
  },
  loadTimelinePreset(id) {
    const p = get().catalog?.timelinePresets.find((x) => x.id === id);
    if (!p) return;
    set({ timeline: clone(p.request), timelineResults: null });
    void get().runTimeline();
  },
  async runTimeline() {
    const { timeline, methods } = get();
    if (!timeline) return;
    const key = timelineKey(timeline, methods);
    const run = ++timelineRun;
    set({ timelineRunning: true, error: null });
    try {
      const results = await runTimeline({ ...timeline, methods });
      if (run === timelineRun) set({ timelineResults: results, timelineKey: key });
    } catch (e) {
      if (run === timelineRun) set({ error: String(e) });
    } finally {
      if (run === timelineRun) set({ timelineRunning: false });
    }
  },
}));

// ------------------------------------------------------------------ failures
export function gpuFault(s: Scenario, dp: number, pp: number, tp: number): GpuFault | undefined {
  return s.failures.gpus.find((f) => f.dp === dp && f.pp === pp && f.tp === tp);
}

export function gpuNode(s: Scenario, dp: number, pp: number, tp: number): number {
  const { dp: D, tp: T } = s.parallel;
  return Math.floor((pp * D * T + dp * T + tp) / s.hardware.gpus_per_node);
}

export function cycleGpu(s: Scenario, dp: number, pp: number, tp: number, slowdown: number): Scenario {
  const rest = s.failures.gpus.filter((f) => !(f.dp === dp && f.pp === pp && f.tp === tp));
  const current = gpuFault(s, dp, pp, tp);
  if (!current) rest.push({ dp, pp, tp, kind: "slow", slowdown });
  else if (current.kind === "slow") rest.push({ dp, pp, tp, kind: "stop", slowdown: 1 });
  s.failures.gpus = rest;
  return s;
}

export function setSlowdown(s: Scenario, dp: number, pp: number, tp: number, slowdown: number): Scenario {
  const f = gpuFault(s, dp, pp, tp);
  if (f && f.kind === "slow") f.slowdown = slowdown;
  return s;
}

export function toggleLink(s: Scenario, dp: number, stage: number, latency: number): Scenario {
  const has = s.failures.links.some((l) => l.dp === dp && l.stage === stage);
  s.failures.links = has
    ? s.failures.links.filter((l) => !(l.dp === dp && l.stage === stage))
    : [...s.failures.links, { dp, stage, extra_latency_ms: latency, bandwidth_factor: 1 }];
  return s;
}

export function toggleNode(s: Scenario, node: number): Scenario {
  s.failures.nodes = s.failures.nodes.includes(node) ? s.failures.nodes.filter((n) => n !== node) : [...s.failures.nodes, node];
  return s;
}

export function clearFailures(s: Scenario): Scenario {
  s.failures = { gpus: [], links: [], nodes: [] };
  return s;
}

export function randomFailures(s: Scenario, severity: Record<string, number>): Scenario {
  const { dp, pp, tp } = s.parallel;
  const pick = (n: number) => Math.floor(Math.random() * n);
  const gpus: GpuFault[] = [];
  const count = 1 + pick(Math.min(4, Math.max(1, Math.floor((dp * pp) / 3))));
  const sevs = Object.values(severity);
  for (let i = 0; i < count; i++) {
    const g = { dp: pick(dp), pp: pick(pp), tp: pick(tp) };
    if (gpus.some((f) => f.dp === g.dp && f.pp === g.pp && f.tp === g.tp)) continue;
    const stop = Math.random() < 0.45;
    gpus.push({ ...g, kind: stop ? "stop" : "slow", slowdown: stop ? 1 : sevs[pick(sevs.length)] });
  }
  s.failures = { gpus, links: [], nodes: [] };
  return s;
}
