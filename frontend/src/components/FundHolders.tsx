import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router";

import { FundHistoryChart } from "../charts/FundCharts";
import { compact, date, pct } from "../lib/format";
import { ErrorBox, Loading } from "./ui";

type Holder = {
  fund_id: string;
  fund: string;
  report_date: string;
  value: number;
  share_of_fund: number;
  action: string;
  change: number | null;
};

type HoldersResponse = {
  us_symbol: string | null;
  funds_tracked: number;
  known: boolean;
  holders: Holder[];
  past_holders: { fund: string; report_date?: string; last_held?: string }[];
  history: { report_date: string; funds: number; value: number }[];
  note: string;
};

const ACTION: Record<string, string> = {
  new: "New position",
  added: "Bought more",
  reduced: "Sold some",
  held: "Little change",
  kept: "Little change",
  unknown: "First report",
};

async function fetchHolders(ticker: string): Promise<HoldersResponse> {
  const response = await fetch(`/api/funds/${encodeURIComponent(ticker)}`);
  if (!response.ok) throw new Error("Could not load fund reports");
  return (await response.json()) as HoldersResponse;
}

function changeLabel(row: Holder): string {
  const label = ACTION[row.action] ?? row.action;
  if ((row.action === "added" || row.action === "reduced") && row.change != null) {
    return `${label} (${pct(row.change, 0, true)})`;
  }
  return label;
}

export function FundHolders({ ticker }: { ticker: string }) {
  const india = /\.(NS|BO)$/i.test(ticker);
  const query = useQuery({
    queryKey: ["fund-holders", ticker],
    queryFn: () => fetchHolders(ticker),
    enabled: !india,
  });

  if (india) {
    return (
      <section className="card" aria-label="Funds holding this stock">
        <h2 className="text-sm font-semibold">Funds holding this stock</h2>
        <p className="muted mt-2 text-sm">13F reports cover US-listed shares. This Indian listing is outside those reports.</p>
      </section>
    );
  }
  if (query.isLoading) return <Loading label="Loading fund holders" />;
  if (query.error) return <ErrorBox error={query.error} title="Fund holders unavailable" />;
  const data = query.data;
  if (!data) return null;

  const history = data.history.map((row) => ({ report_date: row.report_date, value: row.funds, positions: row.funds }));

  return (
    <div className="space-y-4">
      <section className="card" aria-label="Funds holding this stock">
        <p className="eyebrow">13F reports</p>
        <h2 className="mt-1 text-xl font-semibold tracking-tight">Funds holding this stock</h2>
        <p className="muted mt-2 text-sm">
          {data.holders.length} of the {data.funds_tracked} large US investors followed here report holding it.
        </p>
        {data.holders.length > 0 && (
          <div className="holding-list">
            {data.holders.map((row) => (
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
        {data.past_holders.length > 0 && (
          <p className="mt-3 text-sm">
            Held it before, but not in the newest report:{" "}
            {data.past_holders.map((row) => `${row.fund} (${date(row.last_held ?? row.report_date)})`).join(", ")}.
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
