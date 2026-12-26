import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { expect, it, vi } from "vitest";

import { Funds } from "../pages/Funds";

const quarter = { report_date: "2026-09-30", value: 3.27e10, positions: 79 };
const useFund = vi.fn((id: string) => ({
  isPending: false,
  error: null,
  data: {
    id,
    name: id === "2" ? "Viking Global" : "T. Rowe Price",
    report_date: "2026-09-30",
    filed: "2026-11-14",
    holdings: [
      { symbol: "V", name: "Visa", value: 1.5e9, share: 0.047, previous_share: 0.063 },
      { symbol: null, name: "Newco", value: 1e9, share: 0.03, previous_share: 0 },
    ],
    history: [{ ...quarter, report_date: "2026-06-30" }, quarter],
  },
}));
vi.mock("../api/hooks", () => ({
  useFund: (id: string) => useFund(id),
  useFundsOverview: () => ({
    isPending: false,
    error: null,
    data: {
      report_date: "2026-09-30",
      funds: [
        { id: "1", name: "T. Rowe Price", value: 9.9e11, report_date: "2026-09-30" },
        { id: "2", name: "Viking Global", value: 3.27e10, report_date: "2026-09-30" },
      ],
      popular: [{ symbol: "AMZN", name: "Amazon", funds: 2, value: 1e10 }],
      moves: [{ symbol: "V", name: "Visa", bought: 5, sold: 14 }],
    },
  }),
}));

it("shows what funds hold and traded, and switches between funds", async () => {
  render(
    <MemoryRouter initialEntries={["/funds"]}>
      <Funds />
    </MemoryRouter>,
  );
  expect(screen.getByText(/quarter ending Sep 30, 2026. They file/)).toBeInTheDocument();
  const moves = screen.getByRole("region", { name: "What funds bought and sold" });
  await userEvent.click(within(moves).getByRole("button", { name: "View as table" }));
  expect(within(moves).getByRole("row", { name: "Visa V 5 14" })).toBeInTheDocument();
  expect(useFund).toHaveBeenLastCalledWith("1"); // the largest fund first
  await userEvent.selectOptions(screen.getByLabelText("Look at one fund"), "Viking Global");
  expect(useFund).toHaveBeenLastCalledWith("2");
  const positions = screen.getByRole("region", { name: "Largest positions of Viking Global" });
  await userEvent.click(within(positions).getByRole("button", { name: "View as table" }));
  expect(within(positions).getByRole("row", { name: /Visa V 4.7% 6.3% \$1.5B/ })).toBeInTheDocument();
});
