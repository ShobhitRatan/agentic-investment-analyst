import { useState } from "react";

import { ApiError } from "../api/client";
import { useAnalysisRun } from "../api/hooks";
import { useAnalysisStream } from "../api/sse";
import type { AgentEvent } from "../api/types";
import { AgentTimeline } from "../charts/AgentTimeline";
import { NODE_LABEL, nodeStates, tickerStatus, useAnalysisStore, type AgentNode } from "../store/analysis";
import { ReportView } from "./ReportView";
import { ErrorBox } from "./ui";

const EMPTY: AgentEvent[] = [];

/** Live view of one run: stream events, show each ticker's agent graph, then its report. */
export function AgentRun({ runId, showReports = true }: { runId: string; showReports?: boolean }) {
  useAnalysisStream(runId);
  const events = useAnalysisStore((s) => s.events[runId] ?? EMPTY);
  const run = useAnalysisRun(runId);
  const started = events.find((e) => e.type === "run_started");
  const tickers = run.data?.tickers ?? (started?.payload.tickers as string[] | undefined) ?? [];
  const [selected, setSelected] = useState<{ ticker: string; node: AgentNode } | null>(null);

  if (run.error instanceof ApiError && run.error.status === 404) {
    return <p className="muted text-sm">This run is no longer stored. Saved results per ticker are still on the dashboard.</p>;
  }
  if (run.error) return <ErrorBox error={run.error} title="Could not load the analysis run" />;
  const runError = run.data?.errors._run;
  const llmNote = started?.payload.llm_note;

  return (
    <div className="space-y-4">
      {runError && <ErrorBox error={runError} title="The run did not finish" />}
      {started && (
        <p className="muted text-xs">
          Text model: {String(started.payload.llm)}
          {typeof llmNote === "string" && llmNote ? ` (${llmNote})` : ""}. Status: {run.data?.status ?? "running"}.
        </p>
      )}
      {tickers.map((t) => {
        const states = nodeStates(events, t);
        const status = tickerStatus(events, t);
        const report = run.data?.reports[t];
        const error = run.data?.errors[t] ?? (events.find((e) => e.type === "ticker_failed" && e.ticker === t)?.payload.error as string | undefined);
        const sel = selected?.ticker === t ? selected.node : null;
        return (
          <div key={t} className="space-y-3">
            <AgentTimeline ticker={t} states={states} selected={sel} onSelect={(node) => setSelected({ ticker: t, node })} />
            {sel && <NodeDetail node={sel} update={states[sel].update} />}
            {status === "failed" && error && <ErrorBox error={error} title={`${t}: analysis failed`} />}
            {showReports && report && <ReportView report={report} />}
          </div>
        );
      })}
    </div>
  );
}

/** Structured output of one agent node (its summary first, then the fields). */
function NodeDetail({ node, update }: { node: AgentNode; update: Record<string, unknown> | undefined }) {
  const result = update?.[node] as Record<string, unknown> | undefined;
  const summary = typeof result?.summary === "string" ? result.summary : null;
  return (
    <section className="card text-sm" aria-label={`${NODE_LABEL[node]} output`}>
      <h4 className="font-semibold">{NODE_LABEL[node]} output</h4>
      {!update && <p className="muted mt-1 text-xs">This agent has not finished yet.</p>}
      {summary && <p className="mt-1">{summary}</p>}
      {update && (
        <details className="mt-2">
          <summary className="muted cursor-pointer text-xs">All fields</summary>
          <pre className="mt-1 max-h-72 overflow-auto rounded bg-[var(--page)] p-2 text-xs">{JSON.stringify(update, null, 2)}</pre>
        </details>
      )}
    </section>
  );
}
