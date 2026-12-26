import { useMemo, useState } from "react";
import { Link } from "react-router";

import { EquityCurveChart, type EquitySeries } from "../charts/EquityCurveChart";
import { TickerSearch } from "../components/TickerSearch";
import { CloseIcon, Disclaimer, ErrorBox, Loading, Segmented, Stat } from "../components/ui";
import { date, displayName, money, parseDate, pct } from "../lib/format";
import { SYMBOL } from "../lib/symbols";
import type { RiskProfile } from "../api/types";
import { useUi } from "../store/ui";
import { useQuery } from "@tanstack/react-query";

type Holding = {
  symbol: string;
  name: string;
  sector: string | null;
  weight: number;
  close: number;
  momentum: number | null;
  volatility: number | null;
  funds: number | null;
  added: boolean;
};

type Metrics = {
  cagr: number | null;
  sharpe: number | null;
  volatility: number | null;
  max_drawdown: number | null;
};

type PortfolioResponse = {
  market: string;
  risk_profile: string;
  currency_symbol: string;
  as_of: string;
  ranked_from: number;
  holdings: Holding[];
  cash: number;
  expected_volatility: number;
  target_volatility: number;
  max_position: number;
  problems: Record<string, string>;
  disclaimer: string;
  backtest: {
    start: string | null;
    split: string | null;
    end: string | null;
    dates: string[];
    series: { key: string; label: string; equity: number[]; unseen: Metrics; earlier: Metrics }[];
  };
};

const RISKS: { value: RiskProfile; label: string }[] = [
  { value: "conservative", label: "Conservative" },
  { value: "moderate", label: "Moderate" },
  { value: "aggressive", label: "Aggressive" },
];

function drawdowns(equity: number[]): number[] {
  let peak = equity[0] ?? 1;
  return equity.map((value) => {
    peak = Math.max(peak, value);
    return peak > 0 ? value / peak - 1 : 0;
  });
}

async function fetchPortfolio(market: string, risk: string, added: string[], removed: string[]): Promise<PortfolioResponse> {
  const params = new URLSearchParams({ risk_profile: risk });
  for (const symbol of added) params.append("add", symbol);
  for (const symbol of removed) params.append("remove", symbol);
  const response = await fetch(`/api/portfolio/${market}?${params}`);
  if (!response.ok) throw new Error("Could not build the portfolio");
  return (await response.json()) as PortfolioResponse;
}

export function Portfolio() {
  const market = useUi((s) => s.market);
  const risk = useUi((s) => s.riskProfile);
  const setRisk = useUi((s) => s.setRiskProfile);
  const [amount, setAmount] = useState(10000);
  const [added, setAdded] = useState<string[]>([]);
  const [removed, setRemoved] = useState<string[]>([]);
  const query = useQuery({
    queryKey: ["portfolio", market, risk, added, removed],
    queryFn: () => fetchPortfolio(market, risk, added, removed),
  });
  const data = query.data;
  const currency = data?.currency_symbol ?? (market === "IN" ? "₹" : "$");
  const edited = added.length + removed.length > 0;
  const chart = useMemo(() => {
    if (!data?.backtest.dates.length) return null;
    const dates = data.backtest.dates.map(parseDate);
    const series: EquitySeries[] = data.backtest.series.map((row) => ({
      key: row.key,
      label: row.label,
      equity: row.equity,
      drawdown: drawdowns(row.equity),
    }));
    return { dates, series };
  }, [data]);

  return (
    <div className="space-y-5">
      <section>
        <p className="eyebrow">{market === "IN" ? "India" : "United States"}</p>
        <h1 className="page-title">Your portfolio</h1>
        <p className="muted mt-2 max-w-xl text-sm">Pick how much risk you want. Add or remove stocks and the amounts adjust.</p>
        <div className="mt-4 flex flex-wrap items-center gap-3">
          <Segmented label="Risk setting" value={risk} onChange={setRisk} options={RISKS} />
          <div className="portfolio-add">
            <TickerSearch
              label="Add a stock"
              market={market}
              submitLabel="Add"
              placeholder={market === "IN" ? "Add a stock, e.g. Tata Motors" : "Add a stock, e.g. Tesla"}
              onSelect={(symbol) => {
                setRemoved((current) => current.filter((item) => item !== symbol));
                setAdded((current) => (current.includes(symbol) ? current : [...current, symbol]));
              }}
            />
          </div>
          {edited && (
            <button
              type="button"
              className="btn btn-quiet"
              onClick={() => {
                setAdded([]);
                setRemoved([]);
              }}
            >
              Reset to suggested
            </button>
          )}
        </div>
      </section>

      {query.isLoading && <Loading label="Building the portfolio" />}
      {query.error && <ErrorBox error={query.error} title="Could not build the portfolio" />}

      {data && (
        <>
          <section className="card" aria-label="Holdings">
            <div>
              <label className="hero-amount">
                <span className="eyebrow">Amount to invest</span>
                <span className="hero-amount-row">
                  <span aria-hidden="true">{currency}</span>
                  <input
                    className="hero-input"
                    inputMode="decimal"
                    aria-label={`Amount to invest (${currency})`}
                    value={amount.toLocaleString("en-US")}
                    onChange={(event) => setAmount(Number(event.target.value.replace(/[^0-9.]/g, "")) || 0)}
                  />
                </span>
              </label>
              <p className="muted mt-3 text-sm">
                Suggested holdings. Prices as of {date(data.as_of)}, the last finished trading day. Chosen from{" "}
                {data.ranked_from.toLocaleString("en-US")} stocks.
              </p>
            </div>
            <div className="metric-strip">
              <Stat label="Stocks" value={String(data.holdings.length)} hint={`at most ${pct(data.max_position, 0)} in one stock`} />
              <Stat label="Kept in cash" value={pct(data.cash)} hint={money(amount * data.cash, currency, 0)} />
              <Stat
                label="Expected yearly swing"
                value={pct(data.expected_volatility)}
                hint={`limit ${pct(data.target_volatility, 0)}, from recent prices`}
              />
              <Stat label="Suggested check-in" value="Monthly" hint="how often the backtest updates it" />
            </div>
            {Object.entries(data.problems).map(([symbol, message]) => (
              <p key={symbol} className="mt-3 text-sm" role="alert">
                {symbol}: {message}
              </p>
            ))}
            <div className="holding-list">
              {data.holdings.map((row) => {
                const label = row.name === row.symbol ? row.symbol : displayName(row.name);
                const trend = row.momentum != null && row.momentum < 0 ? "trend-down" : row.momentum != null && row.momentum > 0 ? "trend-up" : "";
                const meta = [
                  label === row.symbol ? null : row.symbol,
                  row.added ? "added by you" : null,
                  pct(row.weight),
                  money(row.close, currency),
                  row.sector,
                  `swing ${pct(row.volatility, 0)}`,
                  market === "US" ? `${row.funds ?? SYMBOL.dash} ${row.funds === 1 ? "fund" : "funds"}` : null,
                ].filter(Boolean).join(" · ");
                return (
                  <div key={row.symbol} className="holding-row">
                    <Link to={`/ticker/${encodeURIComponent(row.symbol)}`} className="holding-name">
                      {label}
                      <span className="holding-meta">{meta}</span>
                    </Link>
                    <div className="holding-figures">
                      <span className="holding-amount">{money(amount * row.weight, currency, 0)}</span>
                      <span className={`holding-trend ${trend}`}>{pct(row.momentum, 0, true)}</span>
                    </div>
                    <button
                      type="button"
                      className="icon-btn"
                      aria-label={`Remove ${label}`}
                      onClick={() => {
                        setAdded((current) => current.filter((item) => item !== row.symbol));
                        setRemoved((current) => (current.includes(row.symbol) ? current : [...current, row.symbol]));
                      }}
                    >
                      <CloseIcon />
                    </button>
                  </div>
                );
              })}
            </div>
            <p className="muted mt-4 text-xs">
              Stocks are picked for a strong 12-month trend, with a limit per sector. Calmer stocks get a bigger share.
              When you remove a suggested stock, the next best one takes its place.
              {market === "US"
                ? " Funds holding it counts the large US investors followed here, from their quarterly 13F reports; it does not affect the picks."
                : ""}
            </p>
          </section>

          {chart && <EquityCurveChart dates={chart.dates} series={chart.series} />}

          <section className="card">
            <h2 className="text-sm font-semibold">How this method did in the past</h2>
            <p className="muted text-xs">Suggested stocks only, without your changes. Simulated on past prices after trading costs, not real trades.</p>
            <MetricsTable
              title={`${date(data.backtest.split)} to ${date(data.backtest.end)}: not used to choose the method`}
              series={data.backtest.series}
              field="unseen"
            />
            <MetricsTable
              title={`${date(data.backtest.start)} to ${date(data.backtest.split)}: used to choose the method`}
              series={data.backtest.series}
              field="earlier"
            />
          </section>
          <Disclaimer text={data.disclaimer} />
        </>
      )}
    </div>
  );
}

function MetricsTable({
  title,
  series,
  field,
}: {
  title: string;
  series: PortfolioResponse["backtest"]["series"];
  field: "unseen" | "earlier";
}) {
  return (
    <div className="mt-3 overflow-x-auto">
      <h3 className="text-xs font-semibold">{title}</h3>
      <table className="tabular mt-1 w-full text-left text-sm whitespace-nowrap">
        <thead>
          <tr className="muted text-xs">
            <th className="py-1 pr-3 font-medium" />
            <th className="py-1 pr-3 font-medium">Per year</th>
            <th className="py-1 pr-3 font-medium">Return for risk (Sharpe)</th>
            <th className="py-1 pr-3 font-medium">Yearly swing</th>
            <th className="py-1 font-medium">Worst drop</th>
          </tr>
        </thead>
        <tbody>
          {series.map((row) => (
            <tr key={row.key} className="border-t border-[var(--border)]">
              <td className="py-1 pr-3">{row.label}</td>
              <td className="py-1 pr-3">{pct(row[field].cagr, 1, true)}</td>
              <td className="py-1 pr-3">{row[field].sharpe == null ? SYMBOL.dash : row[field].sharpe.toFixed(2)}</td>
              <td className="py-1 pr-3">{pct(row[field].volatility)}</td>
              <td className="py-1">{pct(row[field].max_drawdown)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
