import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { StockAnalysis } from "../components/StockAnalysis";
import { useUi } from "../store/ui";

const mutate = vi.fn();

// a saved AAPL report from an earlier run (only the fields the dashboard reads)
const aaplReport = {
  symbol: "AAPL",
  action: "buy",
  confidence: 0.46,
  score: 0.29,
  horizon: "3M",
  risk_profile: "moderate",
  currency_symbol: "$",
  data: { last_close: 345.87 },
  forecast: { p50: 0.011, growth: [{ label: "3M", p50: 0.011 }] },
  volatility: { hv20: 0.19, regime: "normal" },
  decision: { position_size_pct: 0.05 },
  warnings: [],
};

vi.mock("../api/hooks", () => ({
  useHealth: () => ({ data: { llm_enabled: true, llm: "ollama/qwen4:35b-a3b", storage: "local" } }),
  useProfiles: () => ({
    data: [{ code: "US", name: "United States", benchmark: "^GSPC", volatility_index: "^VIX", currency: "USD", currency_symbol: "$" }],
  }),
  useVolatility: () => ({ data: { snapshot: { hv_20: 0.12, regime: "low", volidx_level: 15.2, volidx_pct_1y: 0.3 } } }),
  useLatestReports: () => ({
    data: {
      reports: { AAPL: { run_id: "run-1", analyzed_at: "2026-12-05T09:00:00Z", report: aaplReport } },
      symbols: { AAPL: "AAPL", MSFT: "MSFT" },
      missing: ["MSFT"],
      portfolio: null,
    },
  }),
  useAnalysisRun: () => ({ data: undefined }),
  useSearch: () => ({ data: [], isFetching: false, error: null }),
  useStartAnalysis: () => ({ mutate, isPending: false, error: null }),
}));

// the live stream needs EventSource (not in jsdom); activity rendering is covered elsewhere
vi.mock("../components/AgentRun", () => ({ AgentRun: () => null }));

function renderAnalysis() {
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>
        <StockAnalysis />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("StockAnalysis", () => {
  beforeEach(() => {
    mutate.mockReset();
    useUi.setState({
      market: "US",
      horizon: "3M",
      riskProfile: "moderate",
      recentRuns: { US: [], IN: [] },
      watchlists: { US: ["AAPL", "MSFT"], IN: [] },
    });
  });

  it("shows the market banner and saved results per ticker", () => {
    renderAnalysis();
    const banner = screen.getByRole("region", { name: "Market regime" });
    expect(banner).toHaveTextContent("United States");
    expect(within(banner).getByText("Low volatility")).toBeInTheDocument();
    // AAPL has a saved report from an earlier run; MSFT was never analyzed
    expect(screen.getByText("$345.87")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Re-analyze" })).toBeInTheDocument();
    expect(screen.getByText("Not analyzed yet. Open charts, or analyze this stock.")).toBeInTheDocument();
  });

  it("analyzes a single ticker without touching the others", async () => {
    renderAnalysis();
    await userEvent.click(screen.getByRole("button", { name: "Analyze" })); // MSFT's card
    expect(mutate).toHaveBeenCalledWith(
      { tickers: ["MSFT"], horizon: "3M", risk_profile: "moderate", market: "US" },
      expect.anything(),
    );
    // the started run is tracked for the activity view
    const options = mutate.mock.calls[0]?.[1] as { onSuccess: (s: { run_id: string; tickers: string[] }) => void } | undefined;
    expect(options).toBeDefined();
    options?.onSuccess({ run_id: "run-2", tickers: ["MSFT"] });
    expect(useUi.getState().recentRuns.US.map((r) => r.runId)).toEqual(["run-2"]);
  });

  it("edits the watchlist and analyzes all tickers with the chosen settings", async () => {
    renderAnalysis();
    await userEvent.type(screen.getByRole("combobox", { name: "Add ticker" }), "nvda");
    await userEvent.click(screen.getByRole("button", { name: "Add" }));
    await userEvent.click(screen.getByRole("button", { name: "Remove MSFT" }));
    expect(useUi.getState().watchlists.US).toEqual(["AAPL", "NVDA"]);

    await userEvent.click(screen.getByRole("button", { name: "12M" }));
    await userEvent.click(screen.getByRole("button", { name: "Analyze all 2" }));
    expect(mutate).toHaveBeenCalledWith(
      { tickers: ["AAPL", "NVDA"], horizon: "12M", risk_profile: "moderate", market: "US" },
      expect.anything(),
    );
  });
});
