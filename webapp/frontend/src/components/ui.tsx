import type { ReactNode } from "react";

export function Panel({ title, right, children, className = "" }: { title?: ReactNode; right?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={`panel ${className}`}>
      {(title || right) && (
        <header className="flex flex-wrap items-center justify-between gap-x-3 gap-y-2 border-b border-slate-200 px-4 py-2.5 dark:border-white/5">
          <h2 className="panel-title">{title}</h2>
          <div className="flex min-w-0 flex-wrap items-center gap-2">{right}</div>
        </header>
      )}
      <div className="p-4">{children}</div>
    </section>
  );
}

export function Field({ label, children, hint }: { label: ReactNode; children: ReactNode; hint?: ReactNode }) {
  return (
    <label className="block space-y-1">
      <span className="text-[11px] font-medium text-slate-500 dark:text-slate-400">{label}</span>
      {children}
      {hint && <span className="block text-[10px] text-slate-400">{hint}</span>}
    </label>
  );
}

export function Select<T extends string | number>({ value, options, onChange, small, title }: { value: T; options: { value: T; label: string }[]; onChange: (v: T) => void; small?: boolean; title?: string }) {
  return (
    <select
      className={small ? "field-sm" : "field"}
      title={title}
      value={String(value)}
      onChange={(e) => {
        const raw = e.target.value;
        const match = options.find((o) => String(o.value) === raw);
        if (match) onChange(match.value);
      }}
    >
      {options.map((o) => (
        <option key={String(o.value)} value={String(o.value)}>
          {o.label}
        </option>
      ))}
    </select>
  );
}

export function NumberInput({ value, min, max, step = 1, onChange, small, title }: { value: number; min?: number; max?: number; step?: number; onChange: (v: number) => void; small?: boolean; title?: string }) {
  return (
    <input
      type="number"
      className={`${small ? "field-sm" : "field"} font-mono`}
      title={title}
      value={value}
      min={min}
      max={max}
      step={step}
      onChange={(e) => {
        const v = Number(e.target.value);
        if (Number.isFinite(v)) onChange(v);
      }}
    />
  );
}

export function Segmented<T extends string>({ value, options, onChange }: { value: T; options: { value: T; label: string }[]; onChange: (v: T) => void }) {
  return (
    <div className="inline-flex w-full rounded-lg border border-slate-300 bg-slate-100 p-0.5 dark:border-white/10 dark:bg-ink-850">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          onClick={() => onChange(o.value)}
          className={`flex-1 rounded-md px-2 py-1 text-xs font-medium transition ${
            value === o.value ? "bg-white text-slate-900 shadow dark:bg-ink-700 dark:text-white" : "text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-slate-200"
          }`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Toggle({ checked, onChange, label }: { checked: boolean; onChange: (v: boolean) => void; label: ReactNode }) {
  return (
    <button type="button" onClick={() => onChange(!checked)} className="flex w-full items-center justify-between gap-3 text-left text-xs text-slate-600 dark:text-slate-300">
      <span>{label}</span>
      <span className={`relative h-5 w-9 shrink-0 rounded-full transition ${checked ? "bg-sky-500" : "bg-slate-300 dark:bg-ink-600"}`}>
        <span className={`absolute top-0.5 h-4 w-4 rounded-full bg-white shadow transition ${checked ? "left-[18px]" : "left-0.5"}`} />
      </span>
    </button>
  );
}

export function Badge({ tone = "slate", children, title }: { tone?: "slate" | "green" | "red" | "amber" | "sky" | "violet"; children: ReactNode; title?: string }) {
  const tones: Record<string, string> = {
    slate: "bg-slate-200 text-slate-700 dark:bg-white/10 dark:text-slate-300",
    green: "bg-emerald-100 text-emerald-700 dark:bg-emerald-400/15 dark:text-emerald-300",
    red: "bg-rose-100 text-rose-700 dark:bg-rose-400/15 dark:text-rose-300",
    amber: "bg-amber-100 text-amber-800 dark:bg-amber-400/15 dark:text-amber-300",
    sky: "bg-sky-100 text-sky-700 dark:bg-sky-400/15 dark:text-sky-300",
    violet: "bg-violet-100 text-violet-700 dark:bg-violet-400/15 dark:text-violet-300",
  };
  return (
    <span className={`chip ${tones[tone]}`} title={title}>
      {children}
    </span>
  );
}

export function Button({ children, onClick, variant = "ghost", disabled, title, className = "" }: { children: ReactNode; onClick?: () => void; variant?: "primary" | "ghost" | "outline"; disabled?: boolean; title?: string; className?: string }) {
  const styles = {
    primary: "bg-gradient-to-r from-sky-500 to-cyan-400 text-white shadow-glow hover:brightness-110 disabled:opacity-60",
    ghost: "text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-white/5",
    outline: "border border-slate-300 text-slate-700 hover:bg-slate-50 dark:border-white/10 dark:text-slate-200 dark:hover:bg-white/5",
  };
  return (
    <button type="button" title={title} disabled={disabled} onClick={onClick} className={`inline-flex items-center justify-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium transition ${styles[variant]} ${className}`}>
      {children}
    </button>
  );
}
