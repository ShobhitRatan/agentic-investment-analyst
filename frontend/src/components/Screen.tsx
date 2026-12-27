import { useQuery } from "@tanstack/react-query";

import type { Screen as ScreenData, ScreenVerdict } from "../api/types";
import { date } from "../lib/format";
import { Section, Toggle } from "./Company";

/** "PASS" means "skip it" to an investor and "it passed" to everyone else, so the page spells it out. */
const VERDICTS: Record<ScreenVerdict, { label: string; meaning: string; tone: string }> = {
  PROCEED: { label: "Worth a closer look", meaning: "Hard to compete with, and financially sound.", tone: "trend-up" },
  MONITOR: { label: "Watch", meaning: "Hard to compete with, but something in the figures holds it back.", tone: "" },
  "MONITOR WITH CAUTION": { label: "Watch with care", meaning: "Financially sound, but rivals could catch up.", tone: "" },
  PASS: { label: "Skip", meaning: "Weak on both competition and figures, or it fails a key test.", tone: "trend-down" },
};

/** A stock that only fails because figures are missing is not marked down for it. */
export const verdictOf = (screen: { verdict: ScreenVerdict; undecided?: boolean }) =>
  screen.undecided
    ? { label: "Not enough data", meaning: "Too many checks had no data to say either way.", tone: "" }
    : VERDICTS[screen.verdict];

const RESULTS: Record<string, string> = { pass: "Good", partial: "Mixed", fail: "Weak", unknown: "No data" };
const TONES: Record<string, string> = { pass: "trend-up", partial: "", fail: "trend-down", unknown: "muted" };

function useScreen(ticker: string) {
  return useQuery({
    queryKey: ["screen", ticker],
    queryFn: async (): Promise<ScreenData | null> => {
      const response = await fetch(`/api/market/${encodeURIComponent(ticker)}/screen`);
      if (!response.ok) throw new Error("Could not load the business quality screen");
      return (await response.json()) as ScreenData | null;
    },
    staleTime: 60 * 60 * 1000,
  });
}

type Row = { name: string; reason: string; quote?: string; source?: number | null; value: string; tone: string };

function Rows({ title, rows, sources }: { title: string; rows: Row[]; sources: ScreenData["sources"] }) {
  return (
    <section className="card" aria-label={title}>
      <h3 className="font-semibold">{title}</h3>
      <ul className="customer-list">
        {rows.map((row) => {
          const source = row.source == null ? undefined : sources?.[row.source];
          return (
            <li key={row.name}>
              <div className="min-w-0">
                <strong>{row.name}</strong>
                <p className="muted mt-1 text-sm">{row.reason}</p>
                {row.quote && (
                  <p className="muted mt-1 text-xs">
                    “{row.quote}”{" "}
                    {source?.url ? (
                      <a className="underline underline-offset-2" href={source.url} target="_blank" rel="noreferrer">
                        {source.title}
                      </a>
                    ) : (
                      source?.title
                    )}
                  </p>
                )}
              </div>
              <span className={`tabular whitespace-nowrap ${row.tone}`}>{row.value}</span>
            </li>
          );
        })}
      </ul>
    </section>
  );
}

const checks = (rows: ScreenData["quality_rows"]): Row[] =>
  rows.map((row) => ({
    ...row,
    name: row.context_only ? `${row.name} (not counted)` : row.name,
    value: RESULTS[row.result] ?? row.result,
    tone: TONES[row.result] ?? "",
  }));

export function BusinessQuality({ ticker }: { ticker: string }) {
  const { data } = useScreen(ticker);
  if (!data) return null;
  const verdict = verdictOf(data);
  const sources = data.sources ?? [];
  return (
    <Section id="quality" title="Business quality">
      <section className="card" aria-label="Screen result">
        <p className={`text-xl font-semibold ${verdict.tone}`}>{verdict.label}</p>
        <p className="muted mt-1 text-sm">
          {verdict.meaning} {data.undecided ? "" : data.verdict_reason}
        </p>
        <div className="metric-strip">
          <div>
            <span className="eyebrow">Hard to compete with</span>
            <p className="text-lg font-semibold">{data.durability} of 8</p>
          </div>
          <div>
            <span className="eyebrow">Financial checks passed</span>
            <p className="text-lg font-semibold">
              {data.quality_passed} of {data.quality_counted}
            </p>
          </div>
        </div>
        {data.peak_risk && <p className="mt-3 text-sm">Profit margins are far above their own average, so today's profits may not last.</p>}
        {data.preliminary && <p className="mt-3 text-sm">Preliminary: some checks had no data and count as not passed.</p>}
        {(data.questions?.length ?? 0) > 0 && (
          <>
            <h3 className="mt-4 text-sm font-semibold">What to find out next</h3>
            <ul className="mt-1 list-disc space-y-1 pl-5 text-sm">
              {data.questions?.map((q) => <li key={q}>{q}</li>)}
            </ul>
          </>
        )}
        <p className="muted mt-4 text-xs">
          Screened on {date(data.screened_on)} by an AI model with the owner's own checklist. The figures are computed; the other scores are
          the model's judgment and can be wrong. Research, not advice.
        </p>
      </section>
      <Toggle label="every score and its source">
        <Rows
          title="Hard to compete with"
          sources={sources}
          rows={data.durability_rows.map((row) => ({ ...row, value: `${row.score} of 1`, tone: "" }))}
        />
        <Rows title="Financial checks" sources={sources} rows={checks(data.quality_rows)} />
        {(data.repricing_rows?.length ?? 0) > 0 && (
          <Rows title="Could its pricing come under pressure" sources={sources} rows={checks(data.repricing_rows ?? [])} />
        )}
        {(data.gaps?.length ?? 0) > 0 && (
          <section className="card" aria-label="Missing data">
            <h3 className="font-semibold">Missing data</h3>
            <ul className="mt-2 list-disc space-y-1 pl-5 text-sm">
              {data.gaps?.map((gap) => <li key={gap}>{gap}</li>)}
            </ul>
          </section>
        )}
      </Toggle>
    </Section>
  );
}
