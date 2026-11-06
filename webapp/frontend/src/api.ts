import type { Catalog, MethodResult, Scenario, TimelineRequest, TimelineResult } from "./types";

export async function fetchCatalog(): Promise<Catalog> {
  const res = await fetch("/api/catalog");
  if (!res.ok) throw new Error(`catalog: HTTP ${res.status}`);
  return res.json();
}

export type StreamEvent =
  | { type: "start"; scenarioKey: string; methods: string[] }
  | { type: "result"; result: MethodResult }
  | { type: "done" };

/** POST a scenario and receive one server-sent event per finished method. */
export async function simulateStream(
  scenario: Scenario,
  methods: string[],
  onEvent: (event: StreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch("/api/simulate/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ scenario, methods }),
    signal,
  });
  if (!res.ok || !res.body) {
    const detail = await res.text().catch(() => "");
    throw new Error(`simulate: HTTP ${res.status} ${detail}`);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let cut: number;
    while ((cut = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, cut);
      buffer = buffer.slice(cut + 2);
      const name = /^event: (.*)$/m.exec(block)?.[1];
      const data = /^data: (.*)$/m.exec(block)?.[1] ?? "{}";
      const payload = JSON.parse(data);
      if (name === "start") onEvent({ type: "start", ...payload });
      else if (name === "result") onEvent({ type: "result", result: payload });
      else if (name === "done") onEvent({ type: "done" });
    }
  }
}

export async function runTimeline(request: TimelineRequest, signal?: AbortSignal): Promise<TimelineResult[]> {
  const res = await fetch("/api/timeline", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
    signal,
  });
  if (!res.ok) throw new Error(`timeline: HTTP ${res.status} ${await res.text()}`);
  return (await res.json()).results;
}
