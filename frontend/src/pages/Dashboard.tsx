import { Link, useNavigate, useSearchParams } from "react-router";

import { useHealth, useLatestReports, useProfiles, useStartAnalysis, useVolatility } from "../api/hooks";
import type { AnalysisReport, LatestReport, MarketCode, PortfolioSummary } from "../api/types";
import { CorrelationHeatmap } from "../charts/CorrelationHeatmap";
import { OpportunityBubble, type Opportunity } from "../charts/OpportunityBubble";
import { AgentRun } from "../components/AgentRun";
import { AnalysisSettings } from "../components/AnalysisSettings";
import { TickerSearch } from "../components/TickerSearch";
import { ActionBadge, CloseIcon, Disclaimer, ErrorBox, RegimeBadge, Warnings } from "../components/ui";
import { dateTime, isAction, isRegime, money, num, pct } from "../lib/format";
import { SYMBOL } from "../lib/symbols";
import { isFinished, tickerStatus, useAnalysisStore } from "../store/analysis";
import { useUi, type RecentRun } from "../store/ui";


export function Dashboard() {
  const { market, horizon, riskProfile, watchlists, recentRuns, addRun } = useUi();
  const start = useStartAnalysis();
  const [params] = useSearchParams();
  const linkedRun = params.get("run"); // ?run=<id> shows a specific run's activity
  const tickers = watchlists[market];
  const latest = useLatestReports(tickers, market);
  const health = useHealth();
  const runs = recentRuns[market];
  const events = useAnalysisStore((st) => st.events);

  /** Analyze some tickers; results of the other tickers stay as they are. */
  const analyze = (which: string[]) =>
    start.mutate(
      { tickers: which, horizon, risk_profile: riskProfile, market },
      {
        onSuccess: (started) =>
          addRun(market, { runId: started.run_id, tickers: started.tickers, startedAt: new Date().toISOString() }),
      },
    );

  // tickers with an unfinished run (from the live event log of recent runs)
  const busy = new Set<string>();
  for (const r of runs) {
    const ev = events[r.runId] ?? [];
    if (isFinished(ev)) continue;
    for (const t of r.tickers) {
      const st = tickerStatus(ev, t);
      if (st === "queued" || st === "running") busy.add(t);
    }
  }

  const latestReports = latest.data?.reports ?? {};
  // watchlist entry -> stored symbol (bare Indian symbols are analyzed on NSE: ASTRAMICRO -> ASTRAMICRO.NS)
  const symbolOf = (t: string) => latest.data?.symbols[t] ?? t;
  const reports = Object.values(latestReports).map((x) => x.report);
  const activity = linkedRun && !runs.some((r) => r.runId === linkedRun) ? [{ runId: linkedRun, tickers: [], startedAt: "" }, ...runs] : runs;
  return (
    <div className="space-y-6">
      <section>
        <p className="eyebrow">Watchlist</p>
        <h1 className="page-title">Stocks</h1>
        <p className="muted mt-2 max-w-xl text-sm">Open any company's charts, or analyze the stocks on your watchlist below.</p>
      </section>
      <MarketBanner market={market} />

      {/* filters: one row above the content they scope */}
      <div className="flex flex-wrap items-center gap-3">
        <AnalysisSettings />
        <button
          type="button"
          className="btn btn-primary"
          disabled={!tickers.length || start.isPending}
          onClick={() => analyze(tickers)}
        >
          {start.isPending ? "Starting..." : `Analyze all ${tickers.length}`}
        </button>
        <span className="muted text-xs">
          Or analyze one stock from its card.{" "}
          {health.data?.llm_enabled
            ? `Text comes from ${health.data.llm}.`
            : "No language model is configured, so the report uses templates."}
          {health.data?.storage === "temporary" ? " Saved reports on this host are temporary." : ""}
        </span>
      </div>
      {start.error && <ErrorBox error={start.error} title="Could not start the analysis" />}
      {latest.error && <ErrorBox error={latest.error} title="Could not load saved results" />}

      <Watchlist
        market={market}
        latest={latestReports}
        symbolOf={symbolOf}
        busy={busy}
        onAnalyze={(t) => analyze([t])}
        disabled={start.isPending}
      />

      {reports.length > 0 && <Results reports={reports} portfolio={latest.data?.portfolio ?? null} />}

      {activity.length > 0 && <Activity market={market} runs={activity} />}
    </div>
  );
}

function Activity({ market, runs }: { market: MarketCode; runs: RecentRun[] }) {
  const dismissRun = useUi((st) => st.dismissRun);
  const events = useAnalysisStore((st) => st.events);
  return (
    <section aria-label="Agent activity" className="space-y-3">
      <h2 className="text-sm font-semibold">Agent activity</h2>
      {runs.map((r) => {
        const done = isFinished(events[r.runId] ?? []);
        const label = r.tickers.length ? r.tickers.join(", ") : r.runId.slice(0, 8);
        return (
          <details key={r.runId} open={!done} className="card">
            <summary className="flex cursor-pointer flex-wrap items-center gap-2 text-sm">
              <span className="font-semibold">{label}</span>
              <span className="muted text-xs">
                {r.startedAt ? `started ${dateTime(r.startedAt)}` : "linked run"} - {done ? "finished" : "running"}
              </span>
              <button
                type="button"
                className="muted ml-auto text-xs"
                aria-label={`Hide run ${label}`}
                onClick={(e) => {
                  e.preventDefault();
                  dismissRun(market, r.runId);
                }}
              >
                Hide
              </button>
            </summary>
            <div className="mt-3">
              <AgentRun runId={r.runId} showReports={false} />
            </div>
          </details>
        );
      })}
    </section>
  );
}

function MarketBanner({ market }: { market: MarketCode }) {
  const profiles = useProfiles();
  const profile = profiles.data?.find((p) => p.code === market);
  const vol = useVolatility(profile?.benchmark ?? "", "1y", Boolean(profile));
  const snap = vol.data?.snapshot;
  return (
    <section className="card flex flex-wrap items-end gap-x-10 gap-y-4" aria-label="Market regime">
      <div>
        <div className="muted text-xs">Market</div>
        <div className="stat-value">{profile?.name ?? (market === "IN" ? "India" : "United States")}</div>
      </div>
      <div>
        <div className="muted text-xs">Benchmark volatility ({profile?.benchmark ?? SYMBOL.dash})</div>
        <div className="mt-1 flex items-center gap-3">
          <span className="stat-value mt-0">{pct(snap?.hv_20)}</span>
          <RegimeBadge regime={isRegime(snap?.regime) ? snap.regime : null} />
        </div>
      </div>
      <div>
        <div className="muted text-xs">Volatility index ({profile?.volatility_index ?? SYMBOL.dash})</div>
        <div className="stat-value">
          {num(snap?.volidx_level, 2)}
        </div>
        <div className="muted text-xs">({pct(snap?.volidx_pct_1y, 0)} of the past year)</div>
      </div>
      {vol.error && <span className="muted text-xs">Market data unavailable: {vol.error.message}</span>}
    </section>
  );
}

function Watchlist({
  market,
  latest,
  symbolOf,
  busy,
  onAnalyze,
  disabled,
}: {
  market: MarketCode;
  latest: Record<string, LatestReport>;
  symbolOf: (ticker: string) => string;
  busy: Set<string>;
  onAnalyze: (ticker: string) => void;
  disabled: boolean;
}) {
  const { watchlists, addTicker, removeTicker } = useUi();
  return (
    <section aria-label="Watchlist" className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-sm font-semibold">Watchlist ({market === "IN" ? "India" : "US"})</h2>
        <div className="portfolio-add">
          <TickerSearch
            label="Add ticker"
            market={market}
            submitLabel="Add"
            placeholder={market === "IN" ? "Company or ticker, e.g. Tata Consultancy" : "Company or ticker, e.g. Apple"}
            onSelect={(symbol) => addTicker(market, symbol)}
          />
        </div>
      </div>
      <div className="watch-list">
        {watchlists[market].map((t) => {
          const sym = symbolOf(t);
          const item = latest[sym];
          const running = busy.has(sym) || busy.has(t); // runs report resolved symbols
          return (
            <div key={t} className="watch-row" aria-busy={running}>
              <div className="min-w-0">
                <Link to={`/ticker/${encodeURIComponent(sym)}`} className="holding-name">
                  {t}
                </Link>
                {item ? (
                  <ReportCard item={item} />
                ) : (
                  <p className="muted mt-2 text-sm">Not analyzed yet. Open charts, or analyze this stock.</p>
                )}
              </div>
              <div className="watch-actions">
                {item && <div className="watch-price w-full text-right">{money(item.report.data.last_close, item.report.currency_symbol)}</div>}
                <button
                  type="button"
                  className="btn btn-quiet"
                  disabled={running || disabled}
                  onClick={() => onAnalyze(t)}
                >
                  {running ? "Analyzing..." : item ? "Re-analyze" : "Analyze"}
                </button>
                <Link to={`/ticker/${encodeURIComponent(sym)}`} className="btn btn-quiet">
                  Charts
                </Link>
                <button type="button" aria-label={`Remove ${t}`} className="icon-btn" onClick={() => removeTicker(market, t)}>
                  <CloseIcon />
                </button>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}

function ReportCard({ item }: { item: LatestReport }) {
  const report = item.report;
  const growth = report.forecast?.growth ?? [];
  const regime = report.volatility?.regime;
  return (
    <>
      <p className="muted text-xs">
        Analyzed {dateTime(item.analyzed_at)} ({report.horizon}, {report.risk_profile})
      </p>
      {(report.data.history_sessions ?? 0) > 0 && (report.data.history_sessions ?? 0) < 60 && (
        <p className="text-xs">
          <span className="rounded-full border border-[var(--warning)] px-2 py-0.5">
            Recent listing: {report.data.history_sessions} sessions
          </span>
        </p>
      )}
      {isAction(report.action) && <ActionBadge action={report.action} confidence={report.confidence} />}
      <dl className="tabular grid grid-cols-3 gap-1 text-xs">
        {growth.map((g) => (
          <div key={g.label}>
            <dt className="muted">{g.label}</dt>
            <dd>{pct(g.p50, 1, true)}</dd>
          </div>
        ))}
      </dl>
      <RegimeBadge regime={isRegime(regime) ? regime : null} />
      <Warnings items={report.warnings ?? []} />
    </>
  );
}

function Results({ reports, portfolio }: { reports: AnalysisReport[]; portfolio: PortfolioSummary | null }) {
  // single-ticker runs can use different horizons; label honestly when they are mixed
  const horizons = [...new Set(reports.map((r) => r.horizon))];
  const horizon = horizons.length === 1 ? (horizons[0] ?? "") : "horizon";
  const navigate = useNavigate();
  const items: Opportunity[] = reports
    .filter((r) => isAction(r.action) && r.forecast?.p50 != null && r.volatility?.hv20 != null)
    .map((r) => ({
      symbol: r.symbol,
      growth: r.forecast?.p50 ?? 0,
      vol: r.volatility?.hv20 ?? 0,
      confidence: r.confidence,
      action: isAction(r.action) ? r.action : "hold",
    }));
  const ranking = portfolio?.ranking ?? [...reports].sort((a, b) => b.score - a.score).map((r, i) => ({
    rank: i + 1,
    symbol: r.symbol,
    score: r.score,
    confidence: r.confidence,
    position_size_pct: r.decision.position_size_pct,
    action: r.action,
  }));
  const bySymbol = new Map(reports.map((r) => [r.symbol, r]));
  return (
    <section className="space-y-4" aria-label="Results">
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {items.length >= 3 ? (
          <OpportunityBubble items={items} horizon={horizon} onSelect={(s) => navigate(`/ticker/${encodeURIComponent(s)}`)} />
        ) : (
          <div className="card">
            <h3 className="text-sm font-semibold">Opportunities</h3>
            <p className="muted mt-2 text-sm">Analyze at least three stocks to compare projected return and volatility.</p>
          </div>
        )}
        <div className="card">
          <h3 className="text-sm font-semibold">Ranked opportunities</h3>
          <div className="table-scroll">
            <table className="tabular mt-2 w-max min-w-full text-left text-sm">
              <thead>
                <tr className="muted text-xs">
                  <th className="px-2 py-1 font-medium">#</th>
                  <th className="px-2 py-1 font-medium">Ticker</th>
                  <th className="px-2 py-1 font-medium">Signal</th>
                  <th className="px-2 py-1 font-medium">Score</th>
                  <th className="px-2 py-1 font-medium">Median {horizon}</th>
                  <th className="px-2 py-1 font-medium">Size</th>
                </tr>
              </thead>
              <tbody>
                {ranking.map((r) => {
                  const rep = bySymbol.get(r.symbol);
                  return (
                    <tr key={r.symbol} className="border-t border-[var(--border)]">
                      <td className="px-2 py-1.5">{r.rank}</td>
                      <td className="px-2 py-1.5">
                        <Link to={`/ticker/${encodeURIComponent(r.symbol)}`} className="underline-offset-2 hover:underline">
                          {r.symbol}
                        </Link>
                      </td>
                      <td className="px-2 py-1.5">{isAction(r.action) && <ActionBadge action={r.action} confidence={r.confidence} />}</td>
                      <td className="px-2 py-1.5">{num(r.score, 3, true)}</td>
                      <td className="px-2 py-1.5">{pct(rep?.forecast?.p50, 1, true)}</td>
                      <td className="px-2 py-1.5">{pct(r.position_size_pct)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          {portfolio?.notes?.length ? (
            <ul className="muted mt-3 list-disc pl-5 text-xs">
              {portfolio.notes.map((n) => (
                <li key={n}>{n}</li>
              ))}
            </ul>
          ) : null}
          <Disclaimer />
        </div>
      </div>
      {portfolio?.correlation && Object.keys(portfolio.correlation).length > 1 && <CorrelationHeatmap matrix={portfolio.correlation} />}
    </section>
  );
}
