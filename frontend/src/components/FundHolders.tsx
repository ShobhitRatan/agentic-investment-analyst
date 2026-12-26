import { Link } from "react-router";

import { useFundHolders } from "../api/hooks";
import type { FundHolder } from "../api/types";
import { FundHistoryChart } from "../charts/FundCharts";
import { compact, date, pct } from "../lib/format";
import { ErrorBox, Loading } from "./ui";

const ACTION: Record<string, string> = {
  new: "New position",
  added: "Bought more",
  reduced: "Sold some",
  held: "Little change",
  kept: "Little change",
  unknown: "First report",
};

function changeLabel(row: FundHolder): string {
  const label = ACTION[row.action] ?? row.action;
  if ((row.action === "added" || row.action === "reduced") && row.change != null) {
    return `${label} (${pct(row.change, 0, true)})`;
  }
  return label;
}

export function FundHolders({ ticker }: { ticker: string }) {
  const query = useFundHolders(ticker);

  if (query.isLoading) return <Loading label="Loading fund holders" />;
  if (query.error) return <ErrorBox error={query.error} title="Fund holders unavailable" />;
  const data = query.data;
  if (!data) return null;

  if (!data.us_symbol || data.known === false) {
    return (
      <section className="card" aria-label="Funds holding this stock">
        <h2 className="text-sm font-semibold">Funds holding this stock</h2>
        <p className="muted mt-2 text-sm">{data.note}</p>
      </section>
    );
  }
  const holders = data.holders ?? [];
  const past = data.past_holders ?? [];
  const history = (data.history ?? []).map((row) => ({ report_date: row.report_date, value: row.funds, positions: row.funds }));

  return (
    <div className="space-y-4">
      <section className="card" aria-label="Funds holding this stock">
        <p className="eyebrow">13F reports</p>
        <h2 className="mt-1 text-xl font-semibold tracking-tight">Funds holding this stock</h2>
        <p className="muted mt-2 text-sm">
          {holders.length} of the {data.funds_tracked} large US investors followed here report holding it.
        </p>
        {holders.length > 0 && (
          <div className="holding-list">
            {holders.map((row) => (
              <div key={row.fund_id} className="holding-row holder-row">
                <Link to={`/funds?fund=${encodeURIComponent(row.fund_id)}`} className="holding-name">
                  {row.fund}
                  <span className="holding-meta">
                    {row.share_of_fund < 0.0005 ? "<0.1%" : pct(row.share_of_fund)} of the fund · quarter ending {date(row.report_date)}
                  </span>
                </Link>
                <div className="holding-figures">
                  <span className="holding-amount">${compact(row.value)}</span>
                  <span className={`holding-trend ${row.action === "reduced" ? "trend-down" : row.action === "added" || row.action === "new" ? "trend-up" : ""}`}>
                    {changeLabel(row)}
                  </span>
                </div>
              </div>
            ))}
          </div>
        )}
        {past.length > 0 && (
          <p className="mt-3 text-sm">
            Held it before, but not in the newest report:{" "}
            {past.map((row) => `${row.fund} (${date(row.last_held)})`).join(", ")}.
          </p>
        )}
        <p className="muted mt-3 text-xs">{data.note}</p>
      </section>
      {history.length > 1 && (
        <FundHistoryChart
          title="How many funds held this stock"
          subtitle={`Out of the ${data.funds_tracked} followed here, at the end of each quarter.`}
          history={history}
          format={(value) => String(value)}
          valueLabel="funds"
        />
      )}
    </div>
  );
}
