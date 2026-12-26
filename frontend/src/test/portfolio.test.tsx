import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { Portfolio } from "../pages/Portfolio";
import { useUi } from "../store/ui";

const holding = { sector: "Energy", weight: 0.1, close: 50, momentum: 0.4, volatility: 0.2, rank: 1, funds: 7, added: false };
const screened = { verdict: "PASS", path: "cyclical", durability: 2, quality_passed: 4, quality_counted: 7, preliminary: false, screened_on: "2026-12-26" };
const usePortfolio = vi.fn((_market: string, _risk: string, add: string[], remove: string[]) => ({
  isPending: false,
  error: null,
  data: {
    market: "US",
    risk_profile: "moderate",
    currency_symbol: "$",
    as_of: "2026-12-24",
    ranked_from: 472,
    holdings: [
      ...["AAA", "BBB"].filter((s) => !remove.includes(s)).map((symbol) => ({ ...holding, symbol, name: `${symbol} Corp`, screen: symbol === "AAA" ? screened : null })),
      ...add.filter((s) => s !== "BAD").map((symbol) => ({ ...holding, symbol, name: null, rank: null, funds: null, added: true })),
    ],
    cash: 0.8,
    expected_volatility: 0.12,
    target_volatility: 0.15,
    max_position: 0.1,
    problems: add.includes("BAD") ? { BAD: "not found" } : {},
    backtest: null,
    disclaimer: "Not investment advice.",
  },
}));

vi.mock("../api/hooks", () => ({
  usePortfolio: (...args: Parameters<typeof usePortfolio>) => usePortfolio(...args),
  useSearch: () => ({ data: [], isFetching: false, error: null }),
}));

describe("Portfolio", () => {
  beforeEach(() => {
    useUi.setState({ market: "US", riskProfile: "moderate" });
    useUi.getState().resetPortfolio("US");
    render(
      <MemoryRouter>
        <Portfolio />
      </MemoryRouter>,
    );
  });

  it("shows the suggested stocks, their date and the amounts", async () => {
    expect(screen.getByText(/Prices as of Dec 24, 2026/)).toBeInTheDocument();
    const input = screen.getByLabelText(/Amount to invest/);
    await userEvent.clear(input);
    await userEvent.type(input, "5000");
    const row = screen.getByRole("button", { name: /^Remove AAA/ }).parentElement!;
    expect(within(row).getByText("$500")).toBeInTheDocument();
    expect(within(row).getByText(/7 funds/)).toBeInTheDocument();
    expect(within(row).getByText("Skip")).toBeInTheDocument(); // the screen says PASS, which reads like praise
    expect(within(row).getByText(/competition 2 of 8 · figures 4 of 7/)).toBeInTheDocument();
  });

  it("switches risk, adds, removes and resets", async () => {
    await userEvent.click(screen.getByRole("button", { name: "Aggressive" }));
    expect(usePortfolio).toHaveBeenLastCalledWith("US", "aggressive", [], []);
    await userEvent.type(screen.getByRole("combobox"), "tsla{Enter}");
    expect(screen.getByText(/added by you/)).toBeInTheDocument();
    expect(usePortfolio).toHaveBeenLastCalledWith("US", "aggressive", ["TSLA"], []);
    await userEvent.click(screen.getByRole("button", { name: "Remove AAA Corp" }));
    expect(screen.queryByText(/AAA Corp/)).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Reset to suggested" }));
    expect(screen.getByText(/AAA Corp/)).toBeInTheDocument();
    expect(screen.queryByText(/added by you/)).not.toBeInTheDocument();
  });

  it("explains a stock that could not be added", async () => {
    await userEvent.type(screen.getByRole("combobox"), "bad{Enter}");
    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent("BAD was not added: not found.");
    await userEvent.click(within(alert).getByRole("button", { name: "Dismiss" }));
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });
});
