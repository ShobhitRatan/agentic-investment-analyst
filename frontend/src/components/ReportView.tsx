import type { AnalysisReport } from "../api/types";
import { date, isAction, money, num, pct } from "../lib/format";
import { Markdown } from "../lib/markdown";
import { ActionBadge, Disclaimer, Stat, Warnings } from "./ui";

/** One ticker's agent report: decision, key numbers, narrative, warnings and disclaimer. */
export function ReportView({ report }: { report: AnalysisReport }) {
  const d = report.decision;
  const cur = report.currency_symbol;
  const action = isAction(report.action) ? report.action : "hold";
  const band = report.forecast?.growth?.find((g) => g.label === report.horizon);
  return (
    <article className="card" aria-label={`Agent report for ${report.symbol}`}>
      <header className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h3 className="text-base font-semibold">{report.headline}</h3>
          <p className="muted text-xs">
            {report.name ?? report.symbol} - as of {date(report.as_of)} - {report.horizon} horizon, {report.risk_profile} profile -
            text by {report.llm === "none" ? "templates" : report.llm}
          </p>
        </div>
        <ActionBadge action={action} confidence={report.confidence} />
      </header>

      <div className="mt-3 grid grid-cols-2 gap-4 sm:grid-cols-4">
        <Stat label="Composite score" value={num(report.score, 3, true)} hint={`buy above ${num(d.threshold, 2, true)}, sell below ${num(-d.threshold, 2)}`} />
        <Stat label="Suggested size" value={pct(d.position_size_pct)} hint="share of portfolio" />
        <Stat label="Stop / take-profit" value={`${money(d.stop_loss, cur)} / ${money(d.take_profit, cur)}`} hint="ATR based" />
        <Stat
          label={`${report.horizon} range (10th-90th)`}
          value={band ? `${pct(band.p10, 1, true)} to ${pct(band.p90, 1, true)}` : "n/a"}
          hint={band ? `median ${pct(band.p50, 1, true)}` : undefined}
        />
      </div>

      {report.forecast?.vol_outlook && (
        <p className="mt-3 text-sm">
          <span className="font-semibold">Volatility outlook: </span>
          {pct(report.forecast.vol_outlook.direction === "rise" ? report.forecast.vol_outlook.p_rise : 1 - report.forecast.vol_outlook.p_rise, 0)}{" "}
          chance volatility {report.forecast.vol_outlook.direction === "rise" ? "rises" : "eases"} over the next{" "}
          {report.forecast.vol_outlook.horizon_days} sessions
          {report.forecast.vol_outlook.historical_accuracy != null && (
            <span className="muted">
              {" "}
              (right {pct(report.forecast.vol_outlook.historical_accuracy, 0)} of the time at this confidence, out of sample)
            </span>
          )}
        </p>
      )}

      <details className="mt-3 text-sm">
        <summary className="muted cursor-pointer text-xs">How the score was built</summary>
        <table className="tabular mt-2 w-full text-xs">
          <thead>
            <tr className="muted text-left">
              <th className="py-1 font-medium">Input</th>
              <th className="py-1 font-medium">Weight</th>
              <th className="py-1 font-medium">Contribution</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(d.components).map(([k, v]) => (
              <tr key={k} className="border-t border-[var(--border)]">
                <td className="py-1 capitalize">{k}</td>
                <td className="py-1">{num(d.weights[k], 2)}</td>
                <td className="py-1">{num(v, 3, true)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {(d.notes ?? []).length > 0 && (
          <ul className="muted mt-2 list-disc pl-5 text-xs">
            {(d.notes ?? []).map((n) => (
              <li key={n}>{n}</li>
            ))}
          </ul>
        )}
      </details>

      {report.sentiment?.dropped_headlines?.length ? (
        <p className="muted mt-3 text-xs">
          Left out {report.sentiment.dropped_headlines.length} headline(s) that did not name this company.
        </p>
      ) : null}

      <Markdown text={report.narrative} />

      {report.revisions > 0 && (
        <p className="muted mt-2 text-xs">The critic sent the rationale back {report.revisions} time(s) to fix numbers.</p>
      )}
      <Warnings items={[...(report.warnings ?? []), ...(report.errors ?? [])]} />
      <Disclaimer text={report.disclaimer} />
    </article>
  );
}
