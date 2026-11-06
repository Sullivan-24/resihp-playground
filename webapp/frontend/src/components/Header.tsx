import { FileText, Link2, Moon, Sun } from "lucide-react";
import { useState } from "react";
import { useT } from "../lib";
import { shareUrl, useApp, type Tab } from "../store";

export function Header() {
  const t = useT();
  const { tab, setTab, lang, setLang, theme, setTheme, scenario } = useApp();
  const [copied, setCopied] = useState(false);
  const tabs: { id: Tab; label: string }[] = [
    { id: "schedule", label: t("scheduleTab") },
    { id: "timeline", label: t("timelineTab") },
    { id: "methodology", label: t("methodologyTab") },
  ];
  return (
    <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/80 backdrop-blur-xl dark:border-white/5 dark:bg-ink-950/80">
      <div className="mx-auto flex max-w-[1680px] flex-wrap items-center gap-x-6 gap-y-2 px-3 py-2.5 sm:flex-nowrap sm:px-5 sm:py-3">
        <div className="flex min-w-0 flex-1 items-center gap-3 sm:flex-none">
          <div className="grid h-9 w-9 place-items-center rounded-xl bg-gradient-to-br from-sky-500 to-cyan-400 shadow-glow">
            <svg viewBox="0 0 64 64" className="h-6 w-6">
              <path d="M10 42l11-18 10 12 8-10 15 18" stroke="white" strokeWidth="6" fill="none" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </div>
          <div className="min-w-0">
            <h1 className="truncate text-base font-semibold tracking-tight text-slate-900 dark:text-white">{t("title")}</h1>
            <p className="hidden truncate text-xs text-slate-500 dark:text-slate-400 lg:block">{t("subtitle")}</p>
          </div>
        </div>
        <nav className="order-last flex w-full items-center justify-center gap-1 rounded-xl bg-slate-100 p-1 dark:bg-white/5 sm:order-none sm:ml-auto sm:w-auto">
          {tabs.map((x) => (
            <button
              key={x.id}
              onClick={() => setTab(x.id)}
              className={`whitespace-nowrap rounded-lg px-3 py-1.5 text-sm font-medium transition ${tab === x.id ? "bg-white text-slate-900 shadow dark:bg-ink-700 dark:text-white" : "text-slate-500 hover:text-slate-900 dark:text-slate-400 dark:hover:text-white"}`}
            >
              {x.label}
            </button>
          ))}
        </nav>
        <div className="flex items-center gap-1">
          <button
            title={t("share")}
            onClick={async () => {
              if (!scenario) return;
              const url = shareUrl(scenario);
              window.history.replaceState(null, "", url);
              try {
                await navigator.clipboard.writeText(url);
                setCopied(true);
                setTimeout(() => setCopied(false), 1600);
              } catch {
                window.prompt(t("share"), url);
              }
            }}
            className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-sm text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-white/5"
          >
            <Link2 size={16} />
            <span className="hidden xl:inline">{copied ? t("copied") : t("share")}</span>
          </button>
          <a
            href="https://arxiv.org/abs/2605.06374"
            target="_blank"
            rel="noreferrer"
            title={t("paper")}
            className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-sm text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-white/5"
          >
            <FileText size={16} />
            <span className="hidden xl:inline">{t("paper")}</span>
          </a>
          <button onClick={() => setLang(lang === "en" ? "zh" : "en")} className="rounded-lg px-2.5 py-1.5 text-sm text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-white/5">
            {t("langToggle")}
          </button>
          <button title={t("toggleTheme")} aria-label={t("toggleTheme")} onClick={() => setTheme(theme === "dark" ? "light" : "dark")} className="rounded-lg p-2 text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-white/5">
            {theme === "dark" ? <Sun size={16} /> : <Moon size={16} />}
          </button>
        </div>
      </div>
    </header>
  );
}
