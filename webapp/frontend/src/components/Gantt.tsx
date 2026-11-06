import { Pause, Play, RotateCcw } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { KIND_COLORS, KIND_NAMES, fmt, methodColor, pipelineColor, shade, useT } from "../lib";
import { useApp } from "../store";
import type { MethodResult, OpTuple, WorkerInfo } from "../types";

const LABEL_W = 96;
const AXIS_H = 24;
const HEADER_H = 24;

interface Section {
  result: MethodResult;
  workers: WorkerInfo[];
  ops: Map<number, OpTuple[]>;
  top: number;
  rowH: number;
  fullTp: number;
}

function niceStep(span: number, target: number): number {
  const raw = span / target;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const norm = raw / mag;
  return (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
}

export function Gantt({ primary, secondary }: { primary: MethodResult; secondary?: MethodResult | null }) {
  const t = useT();
  const theme = useApp((s) => s.theme);
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [width, setWidth] = useState(900);
  const [hover, setHover] = useState<{ x: number; y: number; lines: string[] } | null>(null);
  const [now, setNow] = useState<number | null>(null);
  const [playing, setPlaying] = useState(false);
  const drag = useRef<{ x: number; t0: number; t1: number } | null>(null);

  const results = useMemo(() => [primary, secondary].filter((r): r is MethodResult => !!r?.ops), [primary, secondary]);
  const maxT = Math.max(1, ...results.map((r) => r.makespan ?? 0));
  const [view, setView] = useState({ t0: 0, t1: maxT });
  useEffect(() => setView({ t0: 0, t1: maxT * 1.01 }), [maxT, primary.method, secondary?.method]);

  const sections: Section[] = useMemo(() => {
    const totalRows = results.reduce((n, r) => n + (r.workers?.length ?? 0), 0);
    const rowH = Math.max(9, Math.min(22, Math.floor(560 / Math.max(1, totalRows))));
    let top = AXIS_H;
    return results.map((result) => {
      const workers = [...(result.workers ?? [])].sort((a, b) => a.pipeline - b.pipeline || a.stage - b.stage);
      const ops = new Map<number, OpTuple[]>();
      for (const op of result.ops ?? []) {
        const list = ops.get(op[0]) ?? [];
        list.push(op);
        ops.set(op[0], list);
      }
      ops.forEach((list) => list.sort((a, b) => a[4] - b[4]));
      const fullTp = Math.max(1, ...workers.map((w) => w.tp));
      const section = { result, workers, ops, top, rowH, fullTp };
      top += HEADER_H + workers.length * rowH + 10;
      return section;
    });
  }, [results]);
  const height = sections.length ? sections[sections.length - 1].top + HEADER_H + sections[sections.length - 1].workers.length * sections[sections.length - 1].rowH + 6 : 120;

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const ro = new ResizeObserver(([entry]) => setWidth(Math.max(400, entry.contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const toX = useCallback((time: number) => LABEL_W + ((time - view.t0) / (view.t1 - view.t0)) * (width - LABEL_W - 8), [view, width]);
  const toT = useCallback((x: number) => view.t0 + ((x - LABEL_W) / (width - LABEL_W - 8)) * (view.t1 - view.t0), [view, width]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    const ctx = canvas.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const dark = theme === "dark";
    const text = dark ? "#cbd5e1" : "#334155";
    const muted = dark ? "rgba(148,163,184,.55)" : "rgba(71,85,105,.6)";
    const grid = dark ? "rgba(148,163,184,.08)" : "rgba(15,23,42,.06)";

    const step = niceStep(view.t1 - view.t0, 10);
    ctx.font = "10px JetBrains Mono, monospace";
    ctx.textBaseline = "middle";
    for (let x = Math.ceil(view.t0 / step) * step; x <= view.t1; x += step) {
      const px = toX(x);
      ctx.strokeStyle = grid;
      ctx.beginPath();
      ctx.moveTo(px, AXIS_H - 4);
      ctx.lineTo(px, height);
      ctx.stroke();
      ctx.fillStyle = muted;
      ctx.textAlign = "center";
      ctx.fillText(x >= 1000 ? `${fmt(x / 1000, 2)}s` : `${fmt(x, 0)}ms`, px, 10);
    }

    for (const sec of sections) {
      const r = sec.result;
      ctx.textAlign = "left";
      ctx.font = "600 11px Inter, sans-serif";
      ctx.fillStyle = methodColor(r.method);
      ctx.fillText(`● ${r.label}`, 6, sec.top + HEADER_H / 2);
      if (r.makespan) {
        const px = toX(r.makespan);
        ctx.strokeStyle = methodColor(r.method);
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(px, sec.top + HEADER_H - 2);
        ctx.lineTo(px, sec.top + HEADER_H + sec.workers.length * sec.rowH);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      sec.workers.forEach((w, row) => {
        const y = sec.top + HEADER_H + row * sec.rowH;
        ctx.fillStyle = row % 2 ? (dark ? "rgba(255,255,255,.015)" : "rgba(15,23,42,.02)") : "transparent";
        ctx.fillRect(LABEL_W, y, width - LABEL_W, sec.rowH);
        ctx.font = `${Math.min(11, sec.rowH - 1)}px JetBrains Mono, monospace`;
        ctx.fillStyle = pipelineColor(w.pipeline);
        ctx.fillRect(4, y + 2, 3, sec.rowH - 4);
        ctx.fillStyle = text;
        if (sec.rowH >= 9) {
          const tpTag = w.tp < sec.fullTp ? ` tp${w.tp}` : "";
          ctx.fillText(`DP${w.pipeline}·S${w.stage}${tpTag}${w.delegated ? " ⇆" : ""}`, 11, y + sec.rowH / 2);
        }
        const ops = sec.ops.get(w.id) ?? [];
        for (const op of ops) {
          const [, kind, mb, , start, end] = op;
          if (end < view.t0 || start > view.t1) continue;
          const x0 = Math.max(LABEL_W, toX(start));
          const x1 = Math.min(width - 4, toX(end));
          if (x1 - x0 < 0.3) continue;
          const future = now !== null && start > now;
          const running = now !== null && start <= now && end > now;
          ctx.globalAlpha = future ? 0.12 : 1;
          ctx.fillStyle = shade(KIND_COLORS[kind], mb);
          const h = sec.rowH - 2;
          if (running) {
            ctx.globalAlpha = 0.25;
            ctx.fillRect(x0, y + 1, x1 - x0, h);
            ctx.globalAlpha = 1;
            ctx.fillRect(x0, y + 1, Math.max(0, toX(now!) - x0), h);
          } else {
            ctx.fillRect(x0, y + 1, x1 - x0, h);
          }
          const home = r.mbPipeline?.[mb];
          if (home !== undefined && home !== w.pipeline) {
            ctx.strokeStyle = pipelineColor(home);
            ctx.lineWidth = 1.5;
            ctx.setLineDash([3, 2]);
            ctx.strokeRect(x0 + 0.75, y + 1.75, Math.max(0, x1 - x0 - 1.5), h - 1.5);
            ctx.setLineDash([]);
            ctx.lineWidth = 1;
          }
          if (x1 - x0 > 16 && sec.rowH >= 12 && !future) {
            ctx.fillStyle = "rgba(255,255,255,.92)";
            ctx.font = `${Math.min(10, sec.rowH - 4)}px JetBrains Mono, monospace`;
            ctx.textAlign = "center";
            ctx.fillText(String(mb), (x0 + x1) / 2, y + sec.rowH / 2);
            ctx.textAlign = "left";
          }
          ctx.globalAlpha = 1;
        }
      });
    }
    if (now !== null) {
      const px = toX(now);
      ctx.strokeStyle = "#f472b6";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(px, AXIS_H - 6);
      ctx.lineTo(px, height);
      ctx.stroke();
      ctx.lineWidth = 1;
    }
  }, [sections, view, width, height, now, theme, toX]);

  useEffect(() => {
    if (!playing) return;
    let raf = 0;
    let last = performance.now();
    const duration = 7000;
    const tick = (ts: number) => {
      const dt = ts - last;
      last = ts;
      setNow((prev) => {
        const next = (prev ?? 0) + (dt / duration) * maxT;
        if (next >= maxT) {
          setPlaying(false);
          return maxT;
        }
        return next;
      });
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, maxT]);

  const onMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    if (drag.current) {
      const span = drag.current.t1 - drag.current.t0;
      const dt = ((drag.current.x - x) / (width - LABEL_W - 8)) * span;
      setView({ t0: drag.current.t0 + dt, t1: drag.current.t1 + dt });
      setHover(null);
      return;
    }
    const time = toT(x);
    for (const sec of sections) {
      const row = Math.floor((y - sec.top - HEADER_H) / sec.rowH);
      if (row < 0 || row >= sec.workers.length) continue;
      const w = sec.workers[row];
      const op = (sec.ops.get(w.id) ?? []).find((o) => o[4] <= time && o[5] >= time);
      if (!op) break;
      const home = sec.result.mbPipeline?.[op[2]] ?? w.pipeline;
      setHover({
        x: x + 14,
        y: y + 10,
        lines: [
          `${KIND_NAMES[op[1]]}  mb ${op[2]} · stage ${op[3]}`,
          `${sec.result.label} · DP${w.pipeline}/S${w.stage} (tp${w.tp})`,
          `${fmt(op[4], 1)} → ${fmt(op[5], 1)} ms  (${fmt(op[5] - op[4], 1)} ms)`,
          ...(home !== w.pipeline ? [`↪ from DP${home}`] : []),
        ],
      });
      return;
    }
    setHover(null);
  };

  const onWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    if (!e.ctrlKey && Math.abs(e.deltaX) > Math.abs(e.deltaY)) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const anchor = toT(e.clientX - rect.left);
    const factor = Math.exp(e.deltaY * 0.0015);
    const t0 = anchor - (anchor - view.t0) * factor;
    const t1 = anchor + (view.t1 - anchor) * factor;
    if (t1 - t0 < 1 || t1 - t0 > maxT * 4) return;
    setView({ t0, t1 });
  };

  if (results.length === 0) return <div className="py-16 text-center text-sm text-slate-400">{t("ganttEmpty")}</div>;

  return (
    <div>
      <div className="mb-2 flex flex-wrap items-center gap-3 text-[11px] text-slate-500 dark:text-slate-400">
        <button onClick={() => { if (now !== null && now >= maxT) setNow(0); setPlaying(!playing); }} className="inline-flex items-center gap-1 rounded-md bg-pink-500/15 px-2 py-1 font-medium text-pink-600 dark:text-pink-300">
          {playing ? <Pause size={13} /> : <Play size={13} />} {playing ? t("pause") : t("play")}
        </button>
        <button onClick={() => { setPlaying(false); setNow(null); setView({ t0: 0, t1: maxT * 1.01 }); }} className="inline-flex items-center gap-1 rounded-md px-2 py-1 hover:bg-slate-100 dark:hover:bg-white/5">
          <RotateCcw size={13} /> {t("reset")}
        </button>
        {KIND_NAMES.map((k, i) => (
          <span key={k} className="flex items-center gap-1">
            <span className="h-2.5 w-4 rounded-sm" style={{ background: KIND_COLORS[i] }} />
            {k === "F" ? "Forward" : k === "B" ? "Backward (input)" : "Backward (weight)"}
          </span>
        ))}
        <span className="flex items-center gap-1">
          <span className="h-2.5 w-4 rounded-sm border border-dashed border-pink-400" /> migrated
        </span>
        <span className="ml-auto hidden lg:inline">{t("zoomHint")}</span>
      </div>
      <div ref={wrapRef} className="scrollbar-thin relative max-h-[640px] overflow-y-auto overflow-x-hidden rounded-xl border border-slate-200 bg-white dark:border-white/5 dark:bg-ink-950/60">
        <canvas
          ref={canvasRef}
          className="block cursor-grab active:cursor-grabbing"
          onMouseMove={onMove}
          onMouseLeave={() => { setHover(null); drag.current = null; }}
          onMouseDown={(e) => { drag.current = { x: e.clientX - e.currentTarget.getBoundingClientRect().left, ...view }; }}
          onMouseUp={() => { drag.current = null; }}
          onDoubleClick={() => setView({ t0: 0, t1: maxT * 1.01 })}
          onWheel={onWheel}
        />
        {hover && (
          <div className="pointer-events-none absolute z-10 rounded-lg border border-slate-200 bg-white/95 px-2.5 py-1.5 font-mono text-[11px] leading-relaxed text-slate-700 shadow-xl dark:border-white/10 dark:bg-ink-800/95 dark:text-slate-200" style={{ left: Math.min(hover.x, width - 260), top: hover.y }}>
            {hover.lines.map((l, i) => (
              <div key={i} className={i === 0 ? "font-semibold" : ""}>{l}</div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
