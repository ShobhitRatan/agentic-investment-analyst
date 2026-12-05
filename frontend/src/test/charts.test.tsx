import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import { AgentTimeline } from "../charts/AgentTimeline";
import { SignalProbabilityBar } from "../charts/SignalProbabilityBar";
import { VolatilityCone } from "../charts/VolatilityCone";
import { AGENT_NODES, type AgentNode, type NodeState } from "../store/analysis";

const cone = [10, 20, 60, 120, 252].map((window, i) => ({
  window,
  min: 0.1,
  p25: 0.15,
  median: 0.2,
  p75: 0.25,
  max: 0.5,
  current: 0.18 + i * 0.01,
  observations: 200,
}));

describe("charts", () => {
  it("every chart has an accessible summary and a table view", async () => {
    render(<VolatilityCone cone={cone} forecast={{ "21": 0.22, "63": 0.21, "252": 0.2 }} />);
    expect(screen.getByRole("img")).toHaveAccessibleName(/Current 20-day volatility 19.0%/);
    await userEvent.click(screen.getByRole("button", { name: "View as table" }));
    const table = screen.getByRole("table");
    expect(table).toHaveTextContent("GARCH forecast");
    // GARCH 21-session forecast is shown at the 20-session window
    expect(screen.getByRole("row", { name: /^20 / })).toHaveTextContent("22.0%");
  });

  it("probability bar labels every part with name and value", () => {
    render(<SignalProbabilityBar probs={{ sell: 0.2, hold: 0.5, buy: 0.3 }} horizonDays={21} />);
    expect(screen.getByRole("listitem", { name: "Buy: 30.0%" })).toBeInTheDocument();
    expect(screen.getByRole("listitem", { name: "Sell: 20.0%" })).toBeInTheDocument();
  });

  it("agent timeline table lists every node with its status", async () => {
    const states = Object.fromEntries(
      AGENT_NODES.map((n, i) => [n, { status: i < 3 ? "done" : "pending", runs: i < 3 ? 1 : 0, elapsedMs: i < 3 ? 1200 : undefined }]),
    ) as Record<AgentNode, NodeState>;
    render(<AgentTimeline ticker="AAPL" states={states} />);
    expect(screen.getByRole("img")).toHaveAccessibleName("AAPL: 3 of 10 agents finished.");
    await userEvent.click(screen.getByRole("button", { name: "View as table" }));
    expect(screen.getAllByRole("row")).toHaveLength(11);
    expect(screen.getByRole("row", { name: /Risk manager waiting/ })).toBeInTheDocument();
  });
});
