import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { PaperTrackRecord } from "../api/types";
import { TrackRecordView } from "../pages/TrackRecord";

const empty: PaperTrackRecord = {
  market: "US",
  first_decision: null,
  last_decision: null,
  last_run: null,
  last_run_note: null,
  stocks: 0,
  dates: [],
  strategies: [],
  agents: [],
  volatility: { recorded: 0, scored: 0, accuracy: null, confident_scored: 0, confident_accuracy: null },
  headlines_saved: 0,
  headlines_labeled: 0,
  min_sessions: 60,
  disclaimer: "Paper trading only",
};

describe("track record", () => {
  it("explains an empty record", () => {
    render(<TrackRecordView record={empty} />);
    expect(screen.getByText(/No decisions yet/)).toBeInTheDocument();
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
  });

  it("does not show a Sharpe ratio before there are enough sessions", () => {
    const strategy = { key: "ppo_sizing", label: "PPO agent", equity: [1, 1.01], drawdown: [0, 0], total_return: 0.01, sharpe: null, max_drawdown: 0, exposure: 0.4 };
    render(
      <TrackRecordView
        record={{
          ...empty,
          first_decision: "2026-12-24",
          last_decision: "2026-12-29",
          stocks: 470,
          dates: ["2026-12-28", "2026-12-29"],
          strategies: [strategy],
          agents: [{ version: "20261225T170000000000", role: "champion", since: "2026-12-24", note: "first agent" }],
        }}
      />,
    );
    expect(screen.getByText(/470 stocks/)).toBeInTheDocument();
    expect(screen.getByRole("row", { name: /PPO agent \+1.00% too early/ })).toBeInTheDocument();
    expect(screen.getByRole("row", { name: /2026-12-25 champion/ })).toBeInTheDocument();
  });
});
