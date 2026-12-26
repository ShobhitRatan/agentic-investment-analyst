import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { AgentEvent } from "../api/types";
import { clusterOrder } from "../lib/cluster";
import { compact, displayName, money, pct } from "../lib/format";
import { Markdown } from "../lib/markdown";
import { SYMBOL } from "../lib/symbols";
import { isFinished, nodeStates, tickerStatus, useAnalysisStore } from "../store/analysis";

describe("format", () => {
  it("formats percentages, money and compact numbers", () => {
    expect(pct(0.2314)).toBe("23.1%");
    expect(pct(0.05, 1, true)).toBe("+5.0%");
    expect(pct(null)).toBe(SYMBOL.dash);
    expect(money(1341.6, "\u20b9")).toBe("\u20b91,341.60");
    expect(money(-2.5, "$")).toBe("-$2.50");
    expect(compact(12900)).toBe("12.9K");
    expect(displayName("TARGET CORP")).toBe("Target Corp.");
    expect(displayName("CHARLES RIVER LABORATORIES INTERNATIONAL, INC.")).toBe("Charles River Laboratories International, Inc.");
    expect(displayName("Viatris Inc")).toBe("Viatris Inc");
    expect(displayName("DIVISLAB.NS")).toBe("DIVISLAB.NS");
  });
});

describe("Markdown", () => {
  it("renders headings, bullets and paragraphs as text only", () => {
    render(<Markdown text={"Intro **bold** text.\n\n### Decision\n\n- one\n- two <script>alert(1)</script>"} />);
    expect(screen.getByRole("heading", { name: "Decision" })).toBeInTheDocument();
    expect(screen.getAllByRole("listitem")).toHaveLength(2);
    expect(screen.getByText("bold").tagName).toBe("STRONG");
    expect(document.querySelector("script")).toBeNull(); // LLM text is never parsed as HTML
    expect(screen.getByText(/<script>/)).toBeInTheDocument();
  });
});

const ev = (seq: number, type: AgentEvent["type"], ticker: string | null, node: string | null, payload = {}): AgentEvent => ({
  seq,
  run_id: "r1",
  type,
  ticker,
  node,
  ts: "2026-12-05T00:00:00Z",
  payload,
});

describe("analysis store", () => {
  it("folds SSE events into node and ticker status, ignoring replays", () => {
    const { addEvent } = useAnalysisStore.getState();
    const events = [
      ev(0, "run_started", null, null, { tickers: ["AAPL"] }),
      ev(1, "node_started", "AAPL", "data"),
      ev(2, "node_finished", "AAPL", "data", { elapsed_ms: 500, update: { data: { summary: "ok" } } }),
      ev(3, "node_started", "AAPL", "volatility"),
      ev(4, "node_finished", "AAPL", "decision"),
      ev(5, "node_finished", "AAPL", "decision"),
    ];
    for (const e of [...events, events[2] as AgentEvent]) addEvent(e); // duplicate seq 2 is dropped
    const stored = useAnalysisStore.getState().events.r1 ?? [];
    expect(stored.map((e) => e.seq)).toEqual([0, 1, 2, 3, 4, 5]);
    const states = nodeStates(stored, "AAPL");
    expect(states.data.status).toBe("done");
    expect(states.data.elapsedMs).toBe(500);
    expect(states.volatility.status).toBe("running");
    expect(states.decision.runs).toBe(2); // a Critic revision
    expect(states.report.status).toBe("pending");
    expect(tickerStatus(stored, "AAPL")).toBe("running");
    expect(isFinished(stored)).toBe(false);
    addEvent(ev(6, "ticker_finished", "AAPL", null));
    addEvent(ev(7, "final", null, null, { status: "completed" }));
    const after = useAnalysisStore.getState().events.r1 ?? [];
    expect(tickerStatus(after, "AAPL")).toBe("done");
    expect(isFinished(after)).toBe(true);
  });
});

describe("clusterOrder", () => {
  it("puts correlated symbols next to each other", () => {
    const m = {
      A: { A: 1, B: 0.1, C: 0.9 },
      B: { A: 0.1, B: 1, C: 0.2 },
      C: { A: 0.9, B: 0.2, C: 1 },
    };
    const order = clusterOrder(m);
    expect(Math.abs(order.indexOf("A") - order.indexOf("C"))).toBe(1);
  });
});
