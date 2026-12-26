import { useState } from "react";
import { Link } from "react-router";

import { usePortfolio } from "../api/hooks";
import type { Portfolio as PortfolioData, PortfolioPeriod, RiskProfile } from "../api/types";
import { DataTable } from "../charts/ChartFrame";
import { EquityCurveChart } from "../charts/EquityCurveChart";
import { TickerSearch } from "../components/TickerSearch";
import { Disclaimer, ErrorBox, Loading, Segmented, Stat } from "../components/ui";
import { date, money, num, parseDate, pct } from "../lib/format";
import { SYMBOL } from "../lib/symbols";
import { useUi } from "../store/ui";

const RISKS: { value: RiskProfile; label: string }[] = [
  { value: "conservative", label: "Conservative" },
  { value: "moderate", label: "Moderate" },
  { value: "aggressive", label: "Aggressive" },
];

/** A ready-made portfolio for the chosen risk setting; the user can add and remove stocks. */
export function Portfolio() {
  const { market, riskProfile, setRiskProfile, portfolioEdits, editPortfolio, resetPortfolio } = useUi();
  const edits = portfolioEdits[market];
  const portfolio = usePortfolio(market, riskProfile, edits.added, edits.removed);
  const edited = edits.added.length + edits.removed.length > 0;
  return (
    <div className="space-y-4">
      <section className="card space-y-3">
        <div>
          <h1 className="text-lg font-semibold">Your {market === "IN" ? "India" : "US"} portfolio</h1>
          <p className="muted text-sm">Pick how much risk you want. Add or remove stocks and the amounts adjust.</p>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <Segmented label="Risk setting" value={riskProfile} onChange={setRiskProfile} options={RISKS} />
          <TickerSearch
            label="Add a stock"
            market={market}
            submitLabel="Add"
            placeholder={market === "IN" ? "Add a stock, e.g. Tata Motors" : "Add a stock, e.g. Tesla"}
            onSelect={(symbol) => editPortfolio(market, symbol, "add")}
          />
          {edited && (
            <button type="button" className="rounded-md border border-[var(--border)] px-3 py-1 text-sm" onClick={() => resetPortfolio(market)}>
              Reset to suggested
            </button>
          )}
        </div>
      </section>
      {portfolio.isPending && <Loading label="Building the portfolio" />}
      {portfolio.error && <ErrorBox error={portfolio.error} title="Could not load the portfolio" />}
      {portfolio.data && <PortfolioView portfolio={portfolio.data} onRemove={(symbol) => editPortfolio(market, symbol, "remove")} />}
    </div>
  );
}

export function PortfolioView({ portfolio: p, onRemove }: { portfolio: PortfolioData; onRemove: (symbol: string) => void }) {
  const [amount, setAmount] = useState("10000");
  const total = Number(amount);
  const hasAmount = amount !== "" && Number.isFinite(total) && total > 0;
  if (!p.as_of) return <p className="card muted text-sm">The first portfolio has not been calculated yet. Please check back later.</p>;
  const problems = Object.entries(p.problems ?? {});
  const holdings = p.holdings ?? [];
  const showFunds = holdings.some((h) => h.funds != null); // US stocks only
  return (
    <>
      {problems.length > 0 && (
        <div className="card border-[var(--warning)] text-sm" role="alert">
          {problems.map(([symbol, why]) => (
            <p key={symbol} className="flex flex-wrap items-center gap-2">
              <span>
                <span className="font-semibold">{symbol}</span> was not added: {why}.
              </span>
              <button type="button" className="tap text-xs underline" onClick={() => onRemove(symbol)}>
                Dismiss
              </button>
            </p>
          ))}
        </div>
      )}
      <section className="card" aria-label="Holdings">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <h2 className="font-semibold">Suggested holdings</h2>
            <p className="muted text-xs">
              Prices as of {date(p.as_of)}, the last finished trading day. Chosen from {(p.ranked_from ?? 0).toLocaleString("en-US")} stocks.
            </p>
          </div>
          <label className="text-xs">
            <span className="muted block">Amount to invest ({p.currency_symbol})</span>
            <input
              inputMode="decimal"
              value={amount}
              onChange={(e) => setAmount(e.target.value.replace(/[^0-9.]/g, ""))}
              className="mt-1 w-32 rounded-md border border-[var(--border)] bg-[var(--surface)] px-2 py-1 text-sm"
            />
          </label>
        </div>
        <div className="mt-3 grid grid-cols-2 gap-3 md:grid-cols-4">
          <Stat label="Stocks" value={String(holdings.length)} hint={`at most ${pct(p.max_position, 0)} in one stock`} />
          <Stat label="Kept in cash" value={pct(p.cash)} hint={hasAmount ? money((p.cash ?? 0) * total, p.currency_symbol, 0) : undefined} />
          <Stat label="Expected yearly swing" value={pct(p.expected_volatility)} hint={`limit ${pct(p.target_volatility, 0)}, from recent prices`} />
          <Stat label="Suggested check-in" value="Monthly" hint="how often the backtest updates it" />
        </div>
        <div className="relative mt-3 overflow-x-auto">
          <table className="tabular w-full text-left text-sm whitespace-nowrap">
            <thead>
              <tr className="muted text-xs">
                <th className="py-1 pr-3 font-medium">Company</th>
                <th className="py-1 pr-3 font-medium">Share</th>
                <th className="py-1 pr-3 font-medium">Amount</th>
                <th className="py-1 pr-3 font-medium">Price</th>
                <th className="py-1 pr-3 font-medium">12-month trend</th>
                <th className="py-1 pr-3 font-medium">Yearly swing</th>
                {showFunds && <th className="py-1 pr-3 font-medium">Funds holding it</th>}
                <th className="py-1 pr-3 font-medium">Sector</th>
                <th className="py-1 font-medium">
                  <span className="sr-only">Remove</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {holdings.map((h) => (
                <tr key={h.symbol} className="border-t border-[var(--border)]">
                  <td className="max-w-56 py-1.5 pr-3 whitespace-normal">
                    <Link to={`/ticker/${encodeURIComponent(h.symbol)}`} className="tap font-semibold underline underline-offset-2">
                      {h.name ?? h.symbol}
                    </Link>
                    <span className="muted block text-xs">
                      {h.symbol}
                      {h.added && ", added by you"}
                    </span>
                  </td>
                  <td className="py-1.5 pr-3">{pct(h.weight)}</td>
                  <td className="py-1.5 pr-3">{hasAmount ? money(h.weight * total, p.currency_symbol, 0) : SYMBOL.dash}</td>
                  <td className="py-1.5 pr-3">{money(h.close, p.currency_symbol)}</td>
                  <td className="py-1.5 pr-3">{pct(h.momentum, 0, true)}</td>
                  <td className="py-1.5 pr-3">{pct(h.volatility, 0)}</td>
                  {showFunds && <td className="py-1.5 pr-3">{h.funds ?? SYMBOL.dash}</td>}
                  <td className="muted py-1.5 pr-3">{h.sector ?? SYMBOL.dash}</td>
                  <td className="py-1.5">
                    <button type="button" className="tap muted text-xs" aria-label={`Remove ${h.name ?? h.symbol}`} onClick={() => onRemove(h.symbol)}>
                      {SYMBOL.cross}
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="muted mt-3 text-xs">
          Stocks are picked for a strong 12-month trend, with a limit per sector. Calmer stocks get a bigger share. When you remove a suggested stock,
          the next best one takes its place.
          {showFunds && " Funds holding it counts the large US investors followed here, from their quarterly 13F reports; it does not affect the picks."}
        </p>
      </section>
      {p.backtest && <BacktestSection backtest={p.backtest} />}
      <Disclaimer text={p.disclaimer} />
    </>
  );
}

function BacktestSection({ backtest: b }: { backtest: NonNullable<PortfolioData["backtest"]> }) {
  const row = (label: string, r: PortfolioPeriod) => [label, pct(r.cagr, 1, true), num(r.sharpe, 2), pct(r.volatility), pct(r.max_drawdown)];
  const columns = ["", "Per year", "Return for risk (Sharpe)", "Yearly swing", "Worst drop"];
  return (
    <>
      <EquityCurveChart
        dates={b.dates.map(parseDate)}
        series={b.series.map((s) => ({ key: s.key, label: s.label, equity: s.equity, drawdown: drawdowns(s.equity) }))}
      />
      <section className="card">
        <h2 className="text-sm font-semibold">How this method did in the past</h2>
        <p className="muted text-xs">
          Suggested stocks only, without your changes. Simulated on past prices after trading costs, not real trades.
        </p>
        <h3 className="mt-3 text-xs font-semibold">
          {date(b.split)} to {date(b.end)}: not used to choose the method
        </h3>
        <DataTable caption="Results in the period not used to choose the method" table={{ columns, rows: b.series.map((s) => row(s.label, s.unseen)) }} />
        <h3 className="mt-3 text-xs font-semibold">
          {date(b.start)} to {date(b.split)}: used to choose the method
        </h3>
        <DataTable caption="Results in the period used to choose the method" table={{ columns, rows: b.series.map((s) => row(s.label, s.earlier)) }} />
      </section>
    </>
  );
}

function drawdowns(equity: number[]): number[] {
  let peak = 1;
  return equity.map((v) => {
    peak = Math.max(peak, v);
    return v / peak - 1;
  });
}
