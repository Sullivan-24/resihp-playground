import { useCallback } from "react";
import { DICTS, type TKey } from "./i18n";
import { useApp } from "./store";

export const KIND_COLORS = ["#3b82f6", "#10b981", "#a855f7"] as const;
export const KIND_NAMES = ["F", "B", "W"] as const;

export const PIPELINE_COLORS = ["#38bdf8", "#f472b6", "#facc15", "#4ade80", "#fb923c", "#a78bfa", "#2dd4bf", "#f87171"];

export const METHOD_COLORS: Record<string, string> = {
  resihp: "#22d3ee",
  greyhound: "#f59e0b",
  greyhound_oracle: "#fcd34d",
  recycle: "#f43f5e",
  recycle_plus: "#fb7185",
  oobleck: "#84cc16",
  oobleck_plus: "#bef264",
  adaptra: "#a78bfa",
  no_mitigation: "#94a3b8",
  fault_free: "#e2e8f0",
};

export const methodColor = (name: string) => {
  if (name === "fault_free" && !document.documentElement.classList.contains("dark")) return "#475569";
  return METHOD_COLORS[name] ?? "#94a3b8";
};
export const pipelineColor = (p: number) => PIPELINE_COLORS[p % PIPELINE_COLORS.length];

export function useT() {
  const lang = useApp((s) => s.lang);
  return useCallback((key: TKey) => DICTS[lang][key], [lang]);
}

export const fmt = (x: number, digits = 2) =>
  Number.isFinite(x) ? x.toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits }) : "–";

export const fmtMs = (ms: number) => (ms >= 1000 ? `${fmt(ms / 1000, 2)} s` : `${fmt(ms, 1)} ms`);
export const pct = (x: number) => `${fmt(x * 100, 1)}%`;

/** Slightly vary a color per micro-batch so neighbouring blocks stay distinguishable. */
export function shade(hex: string, index: number): string {
  const n = parseInt(hex.slice(1), 16);
  const f = 0.82 + 0.18 * ((index * 7) % 5) / 4;
  const r = Math.min(255, Math.round(((n >> 16) & 255) * f));
  const g = Math.min(255, Math.round(((n >> 8) & 255) * f));
  const b = Math.min(255, Math.round((n & 255) * f));
  return `rgb(${r},${g},${b})`;
}

export function severityColor(slowdown: number): string {
  const t = Math.min(1, Math.max(0, (slowdown - 1) / 3));
  const from = [250, 204, 21];
  const to = [234, 88, 12];
  const c = from.map((v, i) => Math.round(v + (to[i] - v) * t));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}
