import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { TickerSearch } from "../components/TickerSearch";

const RESULTS: Record<string, { symbol: string; name: string; exchange: string; market: string; quote_type: string }[]> = {
  anthropic: [
    { symbol: "ANT", name: "Anthropic, PBC", exchange: "NASDAQ", market: "US", quote_type: "EQUITY" },
    { symbol: "ANUU", name: "Leverage Shares 2X Long Anthropic Daily ETF", exchange: "Cboe BZX", market: "US", quote_type: "ETF" },
  ],
  "astra microwave": [
    { symbol: "ASTRAMICRO.NS", name: "Astra Microwave Products", exchange: "NSE", market: "IN", quote_type: "EQUITY" },
    { symbol: "ASTRAMICRO.BO", name: "Astra Microwave Products", exchange: "BSE", market: "IN", quote_type: "EQUITY" },
  ],
};

vi.mock("../api/hooks", () => ({
  useSearch: (q: string) => ({ data: RESULTS[q.toLowerCase()] ?? [], isFetching: false, error: null }),
}));

describe("TickerSearch", () => {
  const onSelect = vi.fn();
  beforeEach(() => onSelect.mockReset());

  it("turns a company name into its ticker", async () => {
    render(<TickerSearch label="Add ticker" submitLabel="Add" onSelect={onSelect} />);
    await userEvent.type(screen.getByRole("combobox", { name: "Add ticker" }), "anthropic");
    const option = await screen.findByRole("option", { name: /ANT\s*Anthropic, PBC/ });
    expect(screen.getByRole("option", { name: /ANUU.*ETF/ })).toBeInTheDocument(); // ETFs are labeled
    await userEvent.click(option);
    expect(onSelect).toHaveBeenCalledWith("ANT");
    expect(screen.getByRole("combobox")).toHaveValue("");
  });

  it("Enter picks the top match, arrow keys pick another", async () => {
    render(<TickerSearch label="Add ticker" submitLabel="Add" onSelect={onSelect} />);
    const box = screen.getByRole("combobox");
    await userEvent.type(box, "astra microwave");
    await screen.findByRole("option", { name: /ASTRAMICRO\.NS/ });
    await userEvent.keyboard("{Enter}");
    expect(onSelect).toHaveBeenLastCalledWith("ASTRAMICRO.NS"); // NSE listing first
    await userEvent.type(box, "astra microwave");
    await screen.findByRole("option", { name: /ASTRAMICRO\.BO/ });
    await userEvent.keyboard("{ArrowDown}{ArrowDown}{Enter}");
    expect(onSelect).toHaveBeenLastCalledWith("ASTRAMICRO.BO");
  });

  it("falls back to the typed text when it looks like a ticker", async () => {
    render(<TickerSearch label="Add ticker" submitLabel="Add" onSelect={onSelect} />);
    await userEvent.type(screen.getByRole("combobox"), "brk-b");
    await userEvent.click(screen.getByRole("button", { name: "Add" }));
    expect(onSelect).toHaveBeenCalledWith("BRK-B");
  });
});
