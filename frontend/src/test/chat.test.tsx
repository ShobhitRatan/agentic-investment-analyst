import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { FundHolders } from "../components/FundHolders";
import { Ask } from "../pages/Ask";
import { useConversation } from "../store/conversation";
import { useUi } from "../store/ui";

const reply = {
  answer: "### Funds holding Micron\n\n- Viking Global: $1.2 billion",
  written_by: "data",
  sources: [{ title: "Funds holding Micron", source: "13F reports for the quarter ending Sep 30, 2026" }],
  stocks: [{ symbol: "MU", name: "Micron" }],
  disclaimer: "Not investment advice.",
};
const mutate = vi.fn();
const holders = vi.fn();
vi.mock("../api/hooks", () => ({
  useChat: () => ({ mutate, isPending: false, error: null }),
  useFundHolders: () => ({ data: holders() }),
}));

describe("Ask", () => {
  beforeEach(() => {
    mutate.mockReset();
    mutate.mockImplementation((_body, { onSuccess }) => onSuccess(reply));
    useConversation.setState({ messages: [] });
    useUi.setState({ market: "US", riskProfile: "moderate" });
  });

  it("asks an example, shows the answer and its source, and sends the history next time", async () => {
    render(
      <MemoryRouter>
        <Ask />
      </MemoryRouter>,
    );
    await userEvent.click(screen.getByRole("button", { name: "Which funds hold Micron?" }));
    expect(screen.getByText(/Viking Global: \$1.2 billion/)).toBeInTheDocument();
    expect(screen.getByText(/quarter ending Sep 30, 2026/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Open MU" })).toHaveAttribute("href", "/ticker/MU");
    await userEvent.type(screen.getByLabelText("Your question"), "Who sold it?{Enter}");
    const body = mutate.mock.calls[1]![0];
    expect(body.question).toBe("Who sold it?");
    expect(body.history).toEqual([
      { role: "user", text: "Which funds hold Micron?" },
      { role: "assistant", text: reply.answer },
    ]);
    await userEvent.click(screen.getByRole("button", { name: "Clear" }));
    expect(screen.queryByText(/Viking Global/)).not.toBeInTheDocument();
  });

  it("gives the question back when the request fails", async () => {
    mutate.mockImplementation((_body, { onError }) => onError(new Error("offline")));
    render(
      <MemoryRouter>
        <Ask />
      </MemoryRouter>,
    );
    await userEvent.type(screen.getByLabelText("Your question"), "Who holds Visa?{Enter}");
    expect(screen.getByLabelText("Your question")).toHaveValue("Who holds Visa?");
    expect(useConversation.getState().messages).toEqual([]);
  });
});

describe("FundHolders", () => {
  it("lists funds and what they did", () => {
    holders.mockReturnValue({
      symbol: "MU",
      us_symbol: "MU",
      funds_tracked: 36,
      known: true,
      note: "From 13F reports.",
      holders: [
        { fund_id: "1", fund: "Viking Global", report_date: "2026-09-30", filed: "2026-11-14", shares: 1, value: 1.2e9, share_of_fund: 0.04, action: "added", change: 0.5 },
      ],
      history: [
        { report_date: "2026-06-30", funds: 2 },
        { report_date: "2026-09-30", funds: 1 },
      ],
      past_holders: [{ fund: "Coatue Management", last_held: "2026-06-30", value: 5 }],
    });
    render(
      <MemoryRouter>
        <FundHolders ticker="MU" />
      </MemoryRouter>,
    );
    expect(screen.getByText("1 of the 36 large US investors followed here report holding it.")).toBeInTheDocument();
    expect(screen.getByText(/Q2 2026: 2; Q3 2026: 1/)).toBeInTheDocument();
    expect(screen.getByText(/Bought more \(\+50%\)/)).toBeInTheDocument();
    expect(screen.getByText(/Coatue Management \(Jun 30, 2026\)/)).toBeInTheDocument();
  });

  it("says why an Indian stock has none", () => {
    holders.mockReturnValue({ symbol: "TCS.NS", us_symbol: null, funds_tracked: 0, note: "Funds do not file 13F reports for shares listed in India." });
    render(<FundHolders ticker="TCS.NS" />);
    expect(screen.getByText(/do not file 13F reports/)).toBeInTheDocument();
  });
});
