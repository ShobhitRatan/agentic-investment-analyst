import { useMemo, useState } from "react";
import { useParams } from "react-router";

import {
  useAnalysisRun,
  useForecast,
  useFundamentals,
  useHistory,
  useIndicators,
  useLatestReports,
  useStartAnalysis,
  useVolatility,
} from "../api/hooks";
import type { Period } from "../api/types";
import { CandlestickChart, type Candle, type SignalMarker } from "../charts/CandlestickChart";
import { ForecastFanChart } from "../charts/ForecastFanChart";
import { IndicatorPanel } from "../charts/IndicatorPanel";
import { SignalProbabilityBar } from "../charts/SignalProbabilityBar";
import { VolatilityCone } from "../charts/VolatilityCone";
import { VolOutlookCard } from "../charts/VolOutlookCard";
import { AgentRun } from "../components/AgentRun";
import { AnalysisSettings } from "../components/AnalysisSettings";
import { FundHolders } from "../components/FundHolders";
import { ReportView } from "../components/ReportView";
import { Disclaimer, ErrorBox, Loading, RegimeBadge, Segmented, Stat, Warnings } from "../components/ui";
import { compact, date, dateTime, isAction, isRegime, money, num, parseDate, pct } from "../lib/format";
import { useUi } from "../store/ui";

const PERIODS: { value: Period; label: string }[] = [
  { value: "6mo", label: "6M" },
  { value: "1y", label: "1Y" },
  { value: "2y", label: "2Y" },
  { value: "5y", label: "5Y" },
];

export function TickerDetail() {
  const { symbol = "" } = useParams();
  const ticker = decodeURIComponent(symbol);
  const [period, setPeriod] = useState<Period>("1y");
  const history = useHistory(ticker, period);
  const indicators = useIndicators(ticker, period);
  const vol = useVolatility(ticker, period);
  const forecast = useForecast(ticker);

  const bars: Candle[] = useMemo(
    () =>
      (history.data?.bars ?? []).map((b) => ({
        date: parseDate(b.date),
        open: b.open,
        high: b.high,
        low: b.low,
        close: b.close,
        volume: b.volume,
      })),
    [history.data],
  );
  // align indicator / regime series to the bars by date
  const aligned = useMemo(() => {
    const ind = indicators.data;
    const v = vol.data;
    const idx = new Map((ind?.dates ?? []).map((d, i) => [d, i]));
    const vIdx = new Map((v?.dates ?? []).map((d, i) => [d, i]));
    const pick = (name: string) =>
      (history.data?.bars ?? []).map((b) => {
        const i = idx.get(b.date);
        return i === undefined ? null : (ind?.series[name]?.[i] ?? null);
      });
    return {
      sma50: pick("sma_50"),
      sma200: pick("sma_200"),
      rsi: pick("rsi_14"),
      macd: pick("macd_hist"),
      pctB: pick("bb_pct_b"),
      regimes: (history.data?.bars ?? []).map((b) => {
        const i = vIdx.get(b.date);
        const r = i === undefined ? null : v?.regimes[i];
        return isRegime(r) ? r : null;
      }),
    };
  }, [indicators.data, vol.data, history.data]);

  // zoom and agent run belong to one ticker + period; a new key falls back to the defaults
  const viewKey = `${ticker}|${period}|${bars.length}`;
  const [zoom, setZoom] = useState<{ key: string; domain: [number, number] } | null>(null);
  const domain: [number, number] =
    zoom?.key === viewKey ? zoom.domain : [Math.max(0, bars.length - 126), Math.max(0, bars.length - 1)]; // ~6 months
  const setDomain = (d: [number, number]) => setZoom({ key: viewKey, domain: d });

  const [agentRun, setAgentRun] = useState<{ ticker: string; runId: string } | null>(null);
  const runId = agentRun?.ticker === ticker ? agentRun.runId : undefined;
  const setRunId = (id: string) => setAgentRun({ ticker, runId: id });
  const run = useAnalysisRun(runId);
  // the last saved analysis of this ticker (from any run, also after a server restart)
  const stored = useLatestReports([ticker]);
  const storedItem = Object.values(stored.data?.reports ?? {})[0];
  const sessionReport = runId ? (run.data?.reports[ticker] ?? Object.values(run.data?.reports ?? {})[0]) : undefined;
  const report = sessionReport ?? storedItem?.report;
  const signals: SignalMarker[] =
    report && isAction(report.action)
      ? [{ date: parseDate(report.as_of), action: report.action, confidence: report.confidence }]
      : [];

  if (history.isLoading) return <Loading label={`Loading ${ticker}`} />;
  if (history.error) return <ErrorBox error={history.error} title={`Could not load ${ticker}`} />;
  const h = history.data;
  if (!h) return null;
  const cur = h.currency_symbol;
  const last = h.bars[h.bars.length - 1];
  const prev = h.bars[h.bars.length - 2];
  const snap = vol.data?.snapshot;

  return (
    <div className="space-y-4">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold">{h.symbol}</h1>
          <p className="muted text-xs">
            {h.exchange} - {h.currency} - data from {h.source}, as of {date(last?.date)}
          </p>
        </div>
        <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
          <Stat label="Last close" value={money(last?.close, cur)} hint={last && prev ? `${pct(last.close / prev.close - 1, 2, true)} on the day` : undefined} />
          {snap?.hv_20 == null && snap?.hv_since_listing != null ? (
            <Stat
              label="Volatility since listing"
              value={pct(snap.hv_since_listing)}
              hint={`annualized, ${snap.history_sessions} sessions (20-day window not applicable yet)`}
            />
          ) : (
            <Stat label="20-day volatility" value={pct(snap?.hv_20)} hint="annualized" />
          )}
          <div>
            <div className="muted text-xs">Regime</div>
            <RegimeBadge regime={isRegime(snap?.regime) ? snap.regime : null} />
          </div>
          <Segmented label="Period" value={period} onChange={setPeriod} options={PERIODS} />
        </div>
      </header>
      {snap?.short_history && <RecentListing sessions={snap.history_sessions ?? h.bars.length} />}
      <Warnings items={h.quality.warnings ?? []} />

      {bars.length > 1 && (
        <>
          <CandlestickChart
            bars={bars}
            sma50={aligned.sma50}
            sma200={aligned.sma200}
            regimes={aligned.regimes}
            signals={signals}
            currencySymbol={cur}
            domain={domain}
            onDomainChange={setDomain}
          />
          {[aligned.rsi, aligned.macd, aligned.pctB].some((series) => series.some((v) => v != null)) ? (
            <IndicatorPanel dates={bars.map((b) => b.date)} rsi={aligned.rsi} macdHist={aligned.macd} pctB={aligned.pctB} domain={domain} />
          ) : (
            <NotYet
              title="Indicators"
              text={`RSI (14), MACD and Bollinger %B need at least 15 to 35 sessions of history; this stock has ${bars.length}.`}
            />
          )}
        </>
      )}

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {vol.data && vol.data.cone.length >= 2 ? (
          <VolatilityCone cone={vol.data.cone} forecast={forecast.data?.volatility_forecast?.avg_vol ?? null} />
        ) : vol.data ? (
          <NotYet
            title="Volatility cone"
            text={`The cone compares volatility over 10 to 252-session windows with their own history; with ${bars.length} sessions there is not enough history yet.`}
          />
        ) : null}
        {forecast.data && (
          <ForecastFanChart
            history={bars.map((b) => ({ date: b.date, close: b.close }))}
            growth={forecast.data.growth}
            currencySymbol={cur}
          />
        )}
      </div>
      {forecast.isLoading && <Loading label="Fitting volatility and forecast models" />}
      {forecast.error && <ErrorBox error={forecast.error} title="Forecast unavailable" />}

      {forecast.data && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          {forecast.data.signal ? (
            <SignalProbabilityBar probs={forecast.data.signal.probs} horizonDays={forecast.data.signal.horizon_days} />
          ) : (
            <section className="card text-sm">
              <h3 className="font-semibold">Model probabilities</h3>
              <p className="muted mt-1">
                No validated buy/sell model for this market: the trained model did not beat simple baselines out of sample, so it is
                not shown.
              </p>
            </section>
          )}
          <ModelNotes regime={forecast.data.regime?.state} warnings={forecast.data.warnings} disclaimer={forecast.data.disclaimer} />
        </div>
      )}
      {forecast.data?.vol_outlook && <VolOutlookCard outlook={forecast.data.vol_outlook} />}

      <FundamentalsCard ticker={ticker} currencySymbol={cur} />
      <FundHolders ticker={ticker} />

      <section className="space-y-3" aria-label="Agent analysis">
        <div className="flex flex-wrap items-center gap-3">
          <h2 className="text-sm font-semibold">Agent analysis</h2>
          <AnalyzeButton ticker={ticker} onStarted={setRunId} />
        </div>
        {runId && <AgentRun runId={runId} />}
        {!runId && storedItem && (
          <>
            <p className="muted text-xs">Last analysis: {dateTime(storedItem.analyzed_at)}. Run the agents again to refresh it.</p>
            <ReportView report={storedItem.report} />
          </>
        )}
      </section>
    </div>
  );
}

function AnalyzeButton({ ticker, onStarted }: { ticker: string; onStarted: (runId: string) => void }) {
  const horizon = useUi((st) => st.horizon);
  const riskProfile = useUi((st) => st.riskProfile);
  const start = useStartAnalysis();
  return (
    <>
      <AnalysisSettings />
      <button
        type="button"
        disabled={start.isPending}
        onClick={() =>
          start.mutate({ tickers: [ticker], horizon, risk_profile: riskProfile }, { onSuccess: (s) => onStarted(s.run_id) })
        }
        className="rounded-md bg-[var(--series-1)] px-3 py-1 text-sm font-semibold text-white disabled:opacity-50"
      >
        Run agents
      </button>
      {start.error && <span className="text-xs text-[var(--sell)]">{start.error.message}</span>}
    </>
  );
}

function ModelNotes({ regime, warnings, disclaimer }: { regime?: string; warnings: string[]; disclaimer: string }) {
  return (
    <section className="card text-sm">
      <h3 className="font-semibold">Model notes</h3>
      {regime && <p className="mt-1">Hidden Markov model market state: {regime} volatility.</p>}
      <Warnings items={warnings} />
      <Disclaimer text={disclaimer} />
    </section>
  );
}

function FundamentalsCard({ ticker, currencySymbol }: { ticker: string; currencySymbol: string }) {
  const f = useFundamentals(ticker);
  if (f.isLoading) return null;
  if (f.error || !f.data) return <p className="muted text-xs">Fundamentals unavailable: {f.error?.message ?? "no data"}</p>;
  const d = f.data;
  const rows: [string, string][] = [
    ["Market cap", d.market_cap != null ? `${currencySymbol}${compact(d.market_cap)}` : "n/a"],
    ["P/E (trailing / forward)", `${num(d.trailing_pe, 1)} / ${num(d.forward_pe, 1)}`],
    ["Price / book", num(d.price_to_book, 2)],
    ["Profit margin", pct(d.profit_margin)],
    ["Return on equity", pct(d.return_on_equity)],
    ["Debt / equity", num(d.debt_to_equity, 2)],
    ["Revenue growth (YoY)", pct(d.revenue_growth, 1, true)],
    ["Earnings growth (YoY)", pct(d.earnings_growth, 1, true)],
    ["Dividend yield", pct(d.dividend_yield, 2)],
    ["Next earnings", date(d.next_earnings_date)],
  ];
  return (
    <section className="card" aria-label="Fundamentals">
      <h3 className="text-sm font-semibold">
        Fundamentals {d.name ? `- ${d.name}` : ""} <span className="muted text-xs font-normal">{[d.sector, d.industry].filter(Boolean).join(" / ")}</span>
      </h3>
      <dl className="tabular mt-2 grid grid-cols-2 gap-x-6 gap-y-1 text-sm sm:grid-cols-3 lg:grid-cols-5">
        {rows.map(([k, v]) => (
          <div key={k}>
            <dt className="muted text-xs">{k}</dt>
            <dd>{v}</dd>
          </div>
        ))}
      </dl>
      <p className="muted mt-2 text-xs">Scored against fixed thresholds, not sector peers (free data has no sector comparison).</p>
    </section>
  );
}

// Sessions of history each measure needs before it applies (window + 1 for returns).
const WINDOWS: [string, number][] = [
  ["RSI (14)", 15],
  ["20-day volatility", 21],
  ["SMA 50", 50],
  ["Volatility regime (1-year percentile)", 60],
  ["60-day volatility", 61],
  ["SMA 200", 200],
  ["GARCH volatility forecast", 201],
  ["ML buy/sell probabilities", 252],
  ["12-month momentum", 253],
];

/** Recent IPO: say which measures do not apply yet instead of showing errors or blanks. */
function RecentListing({ sessions }: { sessions: number }) {
  const notYet = WINDOWS.filter(([, need]) => sessions < need);
  if (!notYet.length) return null;
  return (
    <section className="card border-[var(--warning)] text-sm" aria-label="Recent listing">
      <h2 className="font-semibold">Recently listed: {sessions} trading sessions of history</h2>
      <p className="muted mt-1">
        Measures that need a longer window are not applicable yet, and the agents cap their confidence for this stock.
        Volatility is estimated from all days since listing.
      </p>
      <ul className="mt-2 flex flex-wrap gap-2 text-xs">
        {notYet.map(([name, need]) => (
          <li key={name} className="rounded-full border border-[var(--border)] px-2 py-0.5">
            {name}: needs {need} sessions
          </li>
        ))}
      </ul>
    </section>
  );
}

/** A chart that cannot be drawn yet (e.g. a recent listing): keep its card so the layout is stable. */
function NotYet({ title, text }: { title: string; text: string }) {
  return (
    <section className="card" aria-label={title}>
      <h3 className="text-sm font-semibold">{title}</h3>
      <p className="muted mt-1 text-sm">Not applicable yet. {text}</p>
    </section>
  );
}
