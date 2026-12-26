import { useMemo } from "react";
import { Link, useNavigate, useSearchParams } from "react-router";

import { useFund, useFundsOverview } from "../api/hooks";
import type { FundDetail, FundsOverview } from "../api/types";
import { FundMoves } from "../charts/FundMoves";
import { QuarterColumns } from "../charts/QuarterColumns";
import { RankedBars } from "../charts/RankedBars";
import { ErrorBox, Loading, Stat } from "../components/ui";
import { compact, date, pct } from "../lib/format";
import { SYMBOL } from "../lib/symbols";
import { useUi } from "../store/ui";

const usd = (v: number) => `$${compact(v)}`;

/** What large US investors hold and traded, from their quarterly 13F reports. */
export function Funds() {
  const market = useUi((s) => s.market);
  const overview = useFundsOverview();
  if (overview.isPending) return <Loading label="Loading fund reports" />;
  if (overview.error) return <ErrorBox error={overview.error} title="Could not load the fund reports" />;
  const o = overview.data;
  if (!o.report_date) return <p className="card muted text-sm">No fund reports have been loaded yet. Please check back later.</p>;
  return (
    <div className="space-y-4">
      <section className="card">
        <h1 className="text-lg font-semibold">What large investors hold</h1>
        <p className="muted mt-1 text-sm">
          From the newest 13F reports of {o.funds.length} large US investors, for the quarter ending {date(o.report_date)}. They file up to 45 days
          after a quarter ends and list US-listed shares only, not short positions or cash. They may have traded since.
        </p>
        {market === "IN" && <p className="mt-2 text-sm">Indian funds do not file these reports, so this page covers US-listed stocks only.</p>}
      </section>
      <Overview overview={o} />
      <OneFund funds={o.funds} />
    </div>
  );
}

function Overview({ overview: o }: { overview: FundsOverview }) {
  const navigate = useNavigate();
  const open = (symbol: string) => navigate(`/ticker/${encodeURIComponent(symbol)}`);
  const total = o.funds.length;
  const popular = useMemo(
    () =>
      o.popular.map((p) => ({
        key: p.symbol,
        name: p.name,
        value: p.funds,
        tooltip: [
          { value: `${p.funds} of ${total}`, label: "funds hold it" },
          { value: usd(p.value), label: "held together" },
        ],
      })),
    [o.popular, total],
  );
  return (
    <div className="grid grid-cols-1 items-start gap-4 lg:grid-cols-2">
      <RankedBars
        title="Stocks held by the most funds"
        subtitle={`Number of funds, out of ${total}. Select a stock to open it.`}
        bars={popular}
        valueLabel="Funds holding it"
        format={(v) => String(v)}
        table={{
          columns: ["Company", "Ticker", "Funds", "Value held together"],
          rows: o.popular.map((p) => [p.name, p.symbol, p.funds, usd(p.value)]),
        }}
        onSelect={open}
      />
      <FundMoves
        moves={o.moves}
        subtitle={`Funds that raised or cut their number of shares in the quarter ending ${date(o.report_date)}. Largest differences only.`}
        onSelect={open}
      />
    </div>
  );
}

function OneFund({ funds }: { funds: FundsOverview["funds"] }) {
  const [params, setParams] = useSearchParams();
  const largest = funds.reduce((a, b) => (b.value > a.value ? b : a));
  const asked = params.get("fund");
  const id = funds.some((f) => f.id === asked) ? (asked as string) : largest.id;
  const fund = useFund(id);
  return (
    <section className="space-y-4" aria-label="One fund">
      <div className="card flex flex-wrap items-end justify-between gap-4">
        <label className="min-w-0 text-sm font-semibold">
          Look at one fund
          <select
            value={id}
            onChange={(e) => setParams({ fund: e.target.value }, { replace: true, preventScrollReset: true })}
            className="mt-1 block w-full max-w-full rounded-md border border-[var(--border)] bg-[var(--surface)] px-2 py-1 text-sm font-normal"
          >
            {funds.map((f) => (
              <option key={f.id} value={f.id}>
                {f.name}
              </option>
            ))}
          </select>
        </label>
        {fund.data && <FundStats fund={fund.data} />}
      </div>
      {fund.isPending && <Loading label="Loading the fund" />}
      {fund.error && <ErrorBox error={fund.error} title="Could not load this fund" />}
      {fund.data && <FundCharts fund={fund.data} />}
    </section>
  );
}

function FundStats({ fund: f }: { fund: FundDetail }) {
  const newest = f.history[f.history.length - 1];
  const topTen = f.holdings.slice(0, 10).reduce((sum, h) => sum + h.share, 0);
  return (
    <div className="flex flex-wrap gap-x-8 gap-y-3">
      <Stat label="Reported shares" value={newest ? usd(newest.value) : SYMBOL.dash} hint={`filed ${date(f.filed)}`} />
      <Stat label="Positions" value={newest ? newest.positions.toLocaleString("en-US") : SYMBOL.dash} />
      <Stat label="Largest 10 positions" value={pct(topTen, 0)} hint="of the reported shares" />
    </div>
  );
}

function FundCharts({ fund: f }: { fund: FundDetail }) {
  const navigate = useNavigate();
  const bars = useMemo(
    () =>
      f.holdings.map((h, i) => ({
        key: h.symbol ?? `${i}`,
        name: h.name,
        value: h.share,
        marker: h.previous_share,
        tooltip: [
          { value: pct(h.share), label: "of the fund" },
          { value: h.previous_share === 0 ? "not held" : pct(h.previous_share), label: "a quarter earlier" },
          { value: usd(h.value), label: "value" },
        ],
      })),
    [f.holdings],
  );
  const quarters = useMemo(
    () =>
      f.history.map((q) => ({
        date: q.report_date,
        value: q.value,
        extra: { label: "Positions", value: q.positions.toLocaleString("en-US") },
      })),
    [f.history],
  );
  return (
    <div className="grid grid-cols-1 items-start gap-4 lg:grid-cols-2">
      <RankedBars
        title={`Largest positions of ${f.name}`}
        subtitle="Share of the fund's reported shares by value, so it also moves with prices"
        bars={bars}
        valueLabel={`Quarter ending ${date(f.report_date)}`}
        markerLabel="A quarter earlier"
        format={(v) => pct(v)}
        table={{
          columns: ["Company", "Ticker", "Share of fund", "A quarter earlier", "Value"],
          rows: f.holdings.map((h) => [h.name, h.symbol ?? SYMBOL.dash, pct(h.share), pct(h.previous_share), usd(h.value)]),
        }}
        onSelect={(key) => {
          if (f.holdings.some((h) => h.symbol === key)) navigate(`/ticker/${encodeURIComponent(key)}`);
        }}
      />
      <div className="space-y-4">
        <QuarterColumns
          title={`Reported shares of ${f.name}`}
          subtitle="Value at the end of each quarter. Changes come from prices as well as buying and selling."
          valueLabel="Value"
          quarters={quarters}
          format={usd}
          height={220}
        />
        <p className="muted px-1 text-xs">
          Want to know more? <Link className="tap underline" to="/ask">Ask about this fund</Link>, for example whether it holds a certain stock.
        </p>
      </div>
    </div>
  );
}
