import { create } from "zustand";

import type { AgentEvent } from "../api/types";

export const AGENT_NODES = [
  "data",
  "volatility",
  "technical",
  "fundamental",
  "sentiment",
  "forecast",
  "risk",
  "decision",
  "critic",
  "report",
] as const;
export type AgentNode = (typeof AGENT_NODES)[number];

export const NODE_LABEL: Record<AgentNode, string> = {
  data: "Data",
  volatility: "Volatility",
  technical: "Technical",
  fundamental: "Fundamental",
  sentiment: "Sentiment",
  forecast: "Forecast",
  risk: "Risk manager",
  decision: "Decision",
  critic: "Critic",
  report: "Report",
};

export type NodeStatus = "pending" | "running" | "done" | "failed";

export interface NodeState {
  status: NodeStatus;
  elapsedMs?: number;
  runs: number; // decision / critic can run more than once (Critic revisions)
  update?: Record<string, unknown>;
}

interface AnalysisStore {
  events: Record<string, AgentEvent[]>; // run id -> events ordered by seq
  connected: Record<string, boolean>;
  addEvent: (event: AgentEvent) => void;
  setConnected: (runId: string, connected: boolean) => void;
  reset: (runId: string) => void;
}

export const useAnalysisStore = create<AnalysisStore>((set) => ({
  events: {},
  connected: {},
  addEvent: (event) =>
    set((state) => {
      const list = state.events[event.run_id] ?? [];
      if (list.some((e) => e.seq === event.seq)) return state; // replayed after a reconnect
      const next = [...list, event].sort((a, b) => a.seq - b.seq);
      return { events: { ...state.events, [event.run_id]: next } };
    }),
  setConnected: (runId, connected) => set((state) => ({ connected: { ...state.connected, [runId]: connected } })),
  reset: (runId) =>
    set((state) => {
      const events = { ...state.events };
      delete events[runId];
      return { events };
    }),
}));

/** Status of every agent node for one ticker, folded from the event log. */
export function nodeStates(events: AgentEvent[], ticker: string): Record<AgentNode, NodeState> {
  const out = Object.fromEntries(AGENT_NODES.map((n) => [n, { status: "pending", runs: 0 }])) as Record<
    AgentNode,
    NodeState
  >;
  for (const e of events) {
    if (e.ticker !== ticker || !e.node || !(e.node in out)) continue;
    const node = out[e.node as AgentNode];
    if (e.type === "node_started") {
      node.status = "running";
    } else if (e.type === "node_finished") {
      node.status = "done";
      node.runs += 1;
      node.elapsedMs = typeof e.payload.elapsed_ms === "number" ? e.payload.elapsed_ms : undefined;
      node.update = (e.payload.update as Record<string, unknown> | undefined) ?? undefined;
    } else if (e.type === "node_failed") {
      node.status = "failed";
    }
  }
  // a failed ticker leaves nodes that never ran as pending; mark the data node failed if it aborted
  const failed = events.find((e) => e.type === "ticker_failed" && e.ticker === ticker);
  if (failed && out.data.status === "done" && out.data.update && "aborted" in out.data.update) {
    out.data.status = "failed";
  }
  return out;
}

export type TickerStatus = "queued" | "running" | "done" | "failed";

export function tickerStatus(events: AgentEvent[], ticker: string): TickerStatus {
  if (events.some((e) => e.type === "ticker_failed" && e.ticker === ticker)) return "failed";
  if (events.some((e) => e.type === "ticker_finished" && e.ticker === ticker)) return "done";
  if (events.some((e) => e.ticker === ticker)) return "running";
  return "queued";
}

export function isFinished(events: AgentEvent[]): boolean {
  return events.some((e) => e.type === "final");
}
