import { usePaperTrackRecord } from "../api/hooks";
import type { PaperTrackRecord } from "../api/types";
import { DataTable } from "../charts/ChartFrame";
import { EquityCurveChart } from "../charts/EquityCurveChart";
import { Disclaimer, ErrorBox, Loading, Stat } from "../components/ui";
import { date, num, parseDate, pct } from "../lib/format";
import { useUi } from "../store/ui";

export function TrackRecord() {
  const market = useUi((s) => s.market);
  const record = usePaperTrackRecord(market);
  if (record.isPending) return <Loading label="Loading track record" />;
  if (record.error) return <ErrorBox error={record.error} title="Track record unavailable" />;
  return <TrackRecordView record={record.data} />;
}

export function TrackRecordView({ record: r }: { record: PaperTrackRecord }) {
  const v = r.volatility;
  const sessions = r.dates.length;
  return (
    <div className="space-y-4">
      <section className="card">
        <p className="eyebrow">Paper trading</p>
        <h1 className="page-title">Track record</h1>
        <h2 className="sr-only">Live track record (paper trading)</h2>
        <p className="muted mt-1 text-sm">
          {r.first_decision
            ? `Decisions recorded for ${r.stocks} stocks since ${date(r.first_decision)}, latest ${date(r.last_decision ?? r.first_decision)}.`
            : "No decisions yet. They start with the first run of the daily job."}
        </p>
        <div className="mt-3 grid grid-cols-2 gap-3 md:grid-cols-4">
          <Stat label="Sessions scored" value={String(sessions)} hint={sessions < r.min_sessions ? `${r.min_sessions} needed for a fair comparison` : undefined} />
          <Stat label="Volatility calls right" value={v.accuracy == null ? "n/a" : pct(v.accuracy, 0)} hint={`${v.scored} of ${v.recorded} forecasts scored`} />
          <Stat label="Right when 80%+ confident" value={v.confident_accuracy == null ? "n/a" : pct(v.confident_accuracy, 0)} hint={`${v.confident_scored} forecasts scored`} />
          <Stat label="Headlines saved" value={r.headlines_saved.toLocaleString("en-US")} hint={`${r.headlines_labeled.toLocaleString("en-US")} scored for sentiment`} />
        </div>
      </section>

      {sessions > 1 && (
        <EquityCurveChart
          dates={r.dates.map(parseDate)}
          series={r.strategies.map((s) => ({ key: s.key, label: s.label, equity: s.equity, drawdown: s.drawdown }))}
        />
      )}
      {sessions > 0 && (
        <section className="card">
          <h3 className="text-sm font-semibold">Results so far</h3>
          <DataTable
            caption="Paper trading results"
            table={{
              columns: ["Strategy", "Return", "Sharpe", "Worst drop", "Average held"],
              rows: r.strategies.map((s) => [s.label, pct(s.total_return, 2, true), s.sharpe == null ? "too early" : num(s.sharpe, 2), pct(s.max_drawdown), pct(s.exposure, 0)]),
            }}
          />
        </section>
      )}
      {r.agents.length > 0 && (
        <section className="card">
          <h3 className="text-sm font-semibold">PPO agents</h3>
          <p className="muted text-xs">A newly trained agent replaces the champion only if it does better over {r.min_sessions} sessions on the same days.</p>
          <DataTable
            caption="PPO agents"
            table={{ columns: ["Trained", "Role", "Deciding since", "Note"], rows: r.agents.map((a) => [`${a.version.slice(0, 4)}-${a.version.slice(4, 6)}-${a.version.slice(6, 8)}`, a.role, date(a.since), a.note]) }}
          />
        </section>
      )}
      <Disclaimer text={r.disclaimer} />
    </div>
  );
}
