import type { Action } from "../api/types";
import { ACTION_LABEL, ACTION_SYMBOL, pct } from "../lib/format";
import { ChartFrame } from "./ChartFrame";

interface Props {
  probs: Partial<Record<Action, number>>;
  horizonDays: number;
}

const ORDER: Action[] = ["sell", "hold", "buy"];
const MIN_LABEL_SHARE = 0.12; // narrower parts print no label (value stays in the table / legend)

/**
 * Tall segmented bar: P(sell) / P(hold) / P(buy) from the signal model, one whole split into
 * parts. Plain HTML (no axes needed); every part has an accessible name and shape + label.
 */
export function SignalProbabilityBar({ probs, horizonDays }: Props) {
  const parts = ORDER.map((a) => ({ action: a, p: probs[a] ?? 0 }));
  const summary = parts.map((x) => `${ACTION_LABEL[x.action]} ${pct(x.p, 0)}`).join(", ");
  return (
    <ChartFrame
      title="Model probabilities"
      subtitle={`Chance the price moves enough to count as sell / hold / buy over ${horizonDays} sessions`}
      summary={summary}
      table={{ columns: ["Outcome", "Probability"], rows: parts.map((x) => [ACTION_LABEL[x.action], pct(x.p, 1)]) }}
    >
      <div className="flex h-7 w-full gap-0.5" role="list" aria-label={summary}>
        {parts.map(
          (x) =>
            x.p > 0 && (
              <div
                key={x.action}
                role="listitem"
                tabIndex={0}
                aria-label={`${ACTION_LABEL[x.action]}: ${pct(x.p, 1)}`}
                title={`${ACTION_LABEL[x.action]}: ${pct(x.p, 1)}`}
                className="flex items-center rounded px-2 text-xs font-semibold text-white"
                style={{ width: `${x.p * 100}%`, background: `var(--${x.action})` }}
              >
                {x.p >= MIN_LABEL_SHARE && `${pct(x.p, 0)}`}
              </div>
            ),
        )}
      </div>
      <ul className="mt-2 flex gap-4 text-xs" aria-hidden>
        {parts.map((x) => (
          <li key={x.action} className="muted flex items-center gap-1">
            <span style={{ color: `var(--${x.action})` }}>{ACTION_SYMBOL[x.action]}</span>
            {ACTION_LABEL[x.action]} {pct(x.p, 0)}
          </li>
        ))}
      </ul>
    </ChartFrame>
  );
}
