import { useState, type FormEvent } from "react";

import { useBacktest, useStrategies } from "../api/hooks";
import type { BacktestResponse, Metrics, Period } from "../api/types";
import { EquityCurveChart, type EquitySeries } from "../charts/EquityCurveChart";
import { DataTable } from "../charts/ChartFrame";
import { Disclaimer, ErrorBox, Loading, Warnings } from "../components/ui";
import { date, money, num, parseDate, pct } from "../lib/format";
import { useUi } from "../store/ui";

const PERIODS: Period[] = ["1y", "2y", "5y", "10y"];

export function Backtest() {
  const market = useUi((s) => s.market);
  const strategies = useStrategies();
  const backtest = useBacktest();
  const [ticker, setTicker] = useState(market === "IN" ? "RELIANCE.NS" : "AAPL");
  const [strategy, setStrategy] = useState("sma_cross");
  const [period, setPeriod] = useState<Period>("5y");
  const [cost, setCost] = useState("");

  const submit = (e: FormEvent) => {
    e.preventDefault();
    backtest.mutate({
      ticker: ticker.trim().toUpperCase(),
      strategy: strategy as BacktestResponse["strategy"],
      period,
      cost_bps: cost === "" ? null : Number(cost),
      execution_lag: 1,
    });
  };
  const selected = strategies.data?.find((s) => s.name === strategy);

  return (
    <div className="space-y-4">
      <form onSubmit={submit} className="card flex flex-wrap items-end gap-3" aria-label="Backtest settings">
        <Field label="Ticker" htmlFor="bt-ticker">
          <input id="bt-ticker" value={ticker} onChange={(e) => setTicker(e.target.value)} className="input w-32" />
        </Field>
        <Field label="Strategy" htmlFor="bt-strategy">
          <select id="bt-strategy" value={strategy} onChange={(e) => setStrategy(e.target.value)} className="input">
            {(strategies.data ?? []).map((s) => (
              <option key={s.name} value={s.name}>
                {s.name}
              </option>
            ))}
          </select>
        </Field>
        <Field label="Period" htmlFor="bt-period">
          <select id="bt-period" value={period} onChange={(e) => setPeriod(e.target.value as Period)} className="input">
            {PERIODS.map((p) => (
              <option key={p}>{p}</option>
            ))}
          </select>
        </Field>
        <Field label="Round-trip cost (bps)" htmlFor="bt-cost">
          <input
            id="bt-cost"
            type="number"
            min={0}
            max={500}
            placeholder={market === "IN" ? "25 (default)" : "5 (default)"}
            value={cost}
            onChange={(e) => setCost(e.target.value)}
            className="input w-32"
          />
        </Field>
        <button type="submit" disabled={backtest.isPending} className="rounded-md bg-[var(--series-1)] px-4 py-1.5 text-sm font-semibold text-white disabled:opacity-50">
          {backtest.isPending ? "Running..." : "Run backtest"}
        </button>
        {selected && <p className="muted w-full text-xs">{selected.description}</p>}
      </form>

      {backtest.isPending && <Loading label="Running backtest" />}
      {backtest.error && <ErrorBox error={backtest.error} title="Backtest failed" />}
      {backtest.data && <BacktestResult result={backtest.data} />}
    </div>
  );
}

function Field({ label, htmlFor, children }: { label: string; htmlFor: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-col gap-1">
      <label htmlFor={htmlFor} className="muted text-xs">
        {label}
      </label>
      {children}
    </div>
  );
}

function BacktestResult({ result }: { result: BacktestResponse }) {
  const dates = result.dates.map(parseDate);
  const labels: Record<string, string> = {
    strategy: result.strategy,
    buy_and_hold: "Buy and hold",
    benchmark: result.benchmark_symbol ?? "Benchmark",
  };
  const series: EquitySeries[] = (["strategy", "buy_and_hold", "benchmark"] as const)
    .filter((k) => result.equity[k])
    .map((k) => ({ key: k, label: labels[k] ?? k, equity: result.equity[k] ?? [], drawdown: result.drawdown[k] ?? [] }));
  const cols: [string, Metrics | null | undefined][] = [
    [result.strategy, result.metrics],
    ["Buy and hold", result.buy_and_hold],
    [result.benchmark_symbol ?? "Benchmark", result.benchmark],
  ];
  const metricRows: [string, (m: Metrics) => string][] = [
    ["Total return", (m) => pct(m.total_return, 1, true)],
    ["CAGR", (m) => pct(m.cagr, 1, true)],
    ["Volatility", (m) => pct(m.volatility)],
    ["Sharpe", (m) => num(m.sharpe, 2)],
    ["Sortino", (m) => num(m.sortino, 2)],
    ["Max drawdown", (m) => pct(m.max_drawdown)],
    ["Longest drawdown (days)", (m) => String(m.max_drawdown_days)],
    ["Calmar", (m) => num(m.calmar, 2)],
    ["Hit rate", (m) => pct(m.hit_rate)],
    ["Time in market", (m) => pct(m.exposure, 0)],
    ["Trades", (m) => String(m.trades)],
    ["Cost drag", (m) => pct(m.cost_drag, 2)],
  ];
  const cur = result.currency_symbol;
  return (
    <div className="space-y-4">
      <p className="muted text-xs">
        {result.symbol}, {date(result.start)} to {date(result.end)}. Costs {num(result.cost_bps, 0)} bps round trip, orders filled{" "}
        {result.execution_lag} session(s) after the signal.
      </p>
      <Warnings items={result.warnings} />
      <EquityCurveChart dates={dates} series={series} />
      <section className="card">
        <h3 className="text-sm font-semibold">Metrics</h3>
        <DataTable
          caption="Backtest metrics"
          table={{
            columns: ["Metric", ...cols.filter(([, m]) => m).map(([n]) => n)],
            rows: metricRows.map(([label, f]) => [label, ...cols.filter(([, m]) => m).map(([, m]) => (m ? f(m) : ""))]),
          }}
        />
      </section>
      <section className="card">
        <h3 className="text-sm font-semibold">Trades ({result.trades.length})</h3>
        <DataTable
          caption="Trades"
          table={{
            columns: ["Entry", "Exit", "Entry price", "Exit price", "Return (after costs)", "Days held"],
            rows: [...result.trades].reverse().map((t) => [
              date(t.entry_date),
              t.exit_date ? date(t.exit_date) : "open",
              money(t.entry_price, cur),
              money(t.exit_price, cur),
              pct(t.return_pct, 1, true),
              t.days_held,
            ]),
          }}
        />
        <Disclaimer text={result.disclaimer} />
      </section>
    </div>
  );
}
