import { useMemo, useState } from "react";
import { useParams } from "react-router";

import {
  useAnalysisRun,
  useForecast,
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
import {
  CompanyBusiness,
  CompanyFinancials,
  CompanyHeader,
  CompanyMetrics,
  CompanyOverview,
  Section,
  Toggle,
} from "../components/Company";
import { FundHolders } from "../components/FundHolders";
import { ReportView } from "../components/ReportView";
import { BusinessQuality } from "../components/Screen";
import { Disclaimer, ErrorBox, Loading, RegimeBadge, Segmented, Stat, Warnings } from "../components/ui";
import { date, dateTime, isAction, isRegime, money, parseDate, pct } from "../lib/format";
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
    <div className="company-page">
      <CompanyHeader
        ticker={h.symbol}
        exchange={h.exchange}
        price={money(last?.close, cur)}
        change={last && prev ? last.close / prev.close - 1 : null}
        asOf={date(last?.date)}
      />
      <CompanyMetrics ticker={ticker} currencySymbol={cur} />
      <CompanyOverview ticker={ticker} />
      <CompanyBusiness ticker={ticker} />
      <CompanyFinancials ticker={ticker} currencySymbol={cur} />
      <BusinessQuality ticker={ticker} />

      <Section id="price" title="Share price" aside={<Segmented label="Period" value={period} onChange={setPeriod} options={PERIODS} />}>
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
          <Toggle label="technical indicators">
            {[aligned.rsi, aligned.macd, aligned.pctB].some((series) => series.some((v) => v != null)) ? (
              <IndicatorPanel dates={bars.map((b) => b.date)} rsi={aligned.rsi} macdHist={aligned.macd} pctB={aligned.pctB} domain={domain} />
            ) : (
              <NotYet
                title="Indicators"
                text={`RSI (14), MACD and Bollinger %B need at least 15 to 35 sessions of history; this stock has ${bars.length}.`}
              />
            )}
          </Toggle>
        </>
      )}
        <p className="muted text-xs">
          Prices in {h.currency} from {h.source}, as of {date(last?.date)}.
        </p>
      </Section>

      <Section id="outlook" title="Risk and outlook">
        <div className="card">
          <div className="stat-grid">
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
              <div className="muted mb-1 text-xs">Compared with its own past year</div>
              <RegimeBadge regime={isRegime(snap?.regime) ? snap.regime : null} />
            </div>
          </div>
        </div>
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

      {forecast.data?.vol_outlook && <VolOutlookCard outlook={forecast.data.vol_outlook} />}
      {forecast.data && (
        <Toggle label="model details">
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
        </Toggle>
      )}
      </Section>

      <section id="funds" className="page-section" aria-label="Owners">
        <FundHolders ticker={ticker} />
      </section>

      <Section id="analysis" title="Agent analysis" aside={<AnalyzeButton ticker={ticker} onStarted={setRunId} />}>
        {runId && <AgentRun runId={runId} />}
        {!runId && storedItem && (
          <>
            <p className="muted text-xs">Last analysis: {dateTime(storedItem.analyzed_at)}. Run the agents again to refresh it.</p>
            {forecast.data?.vol_outlook && !storedItem.report.forecast?.vol_outlook && (
              <p className="text-xs">This saved analysis is older than the current volatility outlook. Run the agents again to include it.</p>
            )}
            <ReportView report={storedItem.report} />
          </>
        )}
      </Section>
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
        className="btn btn-primary"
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
