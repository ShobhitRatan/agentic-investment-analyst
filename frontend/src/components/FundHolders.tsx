import { Link } from "react-router";

import { useFundHolders } from "../api/hooks";
import type { FundHolder } from "../api/types";
import { QuarterColumns } from "../charts/QuarterColumns";
import { compact, date, pct } from "../lib/format";

const CHANGE: Record<FundHolder["action"], string> = {
  new: "New position",
  added: "Bought more",
  reduced: "Sold some",
  kept: "Little change",
  unknown: "First report",
};

/** Which large US investors report holding the stock (13F reports). */
export function FundHolders({ ticker }: { ticker: string }) {
  const { data } = useFundHolders(ticker);
  if (!data || (data.us_symbol && !data.funds_tracked)) return null;
  const holders = data.holders ?? [];
  const past = data.past_holders ?? [];
  const history = (data.history ?? []).map((q) => ({ date: q.report_date, value: q.funds }));
  return (
    <div className="space-y-4">
      <section className="card" aria-label="Funds holding this stock">
        <h2 className="text-sm font-semibold">Funds holding this stock</h2>
        {data.us_symbol && data.known && (
          <p className="mt-1 text-sm">
            {holders.length} of the {data.funds_tracked} large US investors followed here report holding it.
          </p>
        )}
        {holders.length > 0 && (
          <div className="relative mt-2 max-h-96 overflow-auto">
            <table className="tabular w-full text-left text-sm whitespace-nowrap">
              <thead>
                <tr className="muted text-xs">
                  <th className="py-1 pr-3 font-medium">Fund</th>
                  <th className="py-1 pr-3 font-medium">Value</th>
                  <th className="py-1 pr-3 font-medium">Share of fund</th>
                  <th className="py-1 pr-3 font-medium">Since last quarter</th>
                  <th className="py-1 font-medium">Quarter ending</th>
                </tr>
              </thead>
              <tbody>
                {holders.map((h) => (
                  <tr key={h.fund} className="border-t border-[var(--border)]">
                    <td className="py-1.5 pr-3 whitespace-normal">
                      <Link className="tap underline underline-offset-2" to={`/funds?fund=${h.fund_id}`}>
                        {h.fund}
                      </Link>
                    </td>
                    <td className="py-1.5 pr-3">${compact(h.value)}</td>
                    <td className="py-1.5 pr-3">{h.share_of_fund < 0.0005 ? "<0.1%" : pct(h.share_of_fund)}</td>
                    <td className="py-1.5 pr-3">
                      {CHANGE[h.action]}
                      {(h.action === "added" || h.action === "reduced") && ` (${pct(h.change, 0, true)})`}
                    </td>
                    <td className="py-1.5">{date(h.report_date)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {past.length > 0 && (
          <p className="mt-2 text-sm">
            Held it before, but not in the newest report: {past.map((p) => `${p.fund} (${date(p.last_held)})`).join(", ")}.
          </p>
        )}
        <p className="muted mt-2 text-xs">{data.note}</p>
      </section>
      {history.length > 1 && (
        <QuarterColumns
          title="How many funds held this stock"
          subtitle={`Out of the ${data.funds_tracked} followed here, at the end of each quarter`}
          valueLabel="Funds"
          quarters={history}
          format={String}
          height={150}
        />
      )}
    </div>
  );
}
