import { Link, useNavigate } from "react-router";

import { useLatestReports } from "../api/hooks";
import { TickerSearch } from "../components/TickerSearch";
import { ActionBadge } from "../components/ui";
import { isAction } from "../lib/format";
import { useUi } from "../store/ui";

/** Entry point to the per-stock chart pages: search any company, or pick from the watchlist. */
export function Stocks() {
  const market = useUi((s) => s.market);
  const watchlist = useUi((s) => s.watchlists[market]);
  const latest = useLatestReports(watchlist, market);
  const navigate = useNavigate();
  const open = (symbol: string) => navigate(`/ticker/${encodeURIComponent(symbol)}`);

  return (
    <div className="space-y-6">
      <section className="card space-y-2">
        <h1 className="text-lg font-semibold">Stocks</h1>
        <p className="muted text-sm">
          Open a stock's charts: price and volume, indicators, volatility cone, projected range, fundamentals and its
          agent analysis.
        </p>
        <TickerSearch
          label="Open a stock"
          submitLabel="Open"
          placeholder="Company or ticker, e.g. Anthropic or TCS"
          onSelect={open}
        />
      </section>

      <section aria-label="Watchlist stocks" className="space-y-2">
        <h2 className="text-sm font-semibold">Your {market === "IN" ? "India" : "US"} watchlist</h2>
        {watchlist.length === 0 && <p className="muted text-sm">The watchlist is empty. Add stocks on the dashboard.</p>}
        <ul className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
          {watchlist.map((t) => {
            const symbol = latest.data?.symbols[t] ?? t;
            const report = latest.data?.reports[symbol]?.report;
            return (
              <li key={t}>
                <Link
                  to={`/ticker/${encodeURIComponent(symbol)}`}
                  className="card flex items-center justify-between gap-2 hover:border-[var(--series-1)]"
                >
                  <span>
                    <span className="font-semibold">{symbol}</span>
                    {report?.name && <span className="muted block text-xs">{report.name}</span>}
                  </span>
                  {report && isAction(report.action) && <ActionBadge action={report.action} />}
                </Link>
              </li>
            );
          })}
        </ul>
      </section>
    </div>
  );
}
