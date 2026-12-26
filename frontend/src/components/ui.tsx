import type { ReactNode } from "react";

import type { Action, Regime } from "../api/types";
import { ACTION_LABEL, ACTION_SYMBOL, pct, REGIME_LABEL } from "../lib/format";

export const DISCLAIMER =
  "Not financial advice. Automated research for education only; models can be wrong and past performance does not predict future results.";

/** Shown under every recommendation (spec). */
export function Disclaimer({ text = DISCLAIMER }: { text?: string }) {
  return (
    <p className="muted mt-3 border-t border-[var(--border)] pt-2 text-xs" role="note">
      {text}
    </p>
  );
}

/** Action with shape + label + color, never color alone. */
export function ActionBadge({ action, confidence }: { action: Action; confidence?: number }) {
  return (
    <span
      className="inline-flex w-fit items-center gap-1 whitespace-nowrap rounded-full border px-2 py-0.5 text-xs font-semibold"
      style={{ borderColor: `var(--${action})` }}
    >
      <span aria-hidden style={{ color: `var(--${action})` }}>
        {ACTION_SYMBOL[action]}
      </span>
      {ACTION_LABEL[action]}
      {confidence != null && <span className="muted font-normal">{pct(confidence, 0)} confidence</span>}
    </span>
  );
}

export function RegimeBadge({ regime }: { regime: Regime | null | undefined }) {
  if (!regime) return <span className="muted text-xs">regime n/a</span>;
  return (
    <span className="inline-flex items-center gap-1 text-xs">
      <span aria-hidden className="inline-block h-2 w-3 rounded-sm" style={{ background: `var(--regime-${regime})` }} />
      {REGIME_LABEL[regime]} volatility
    </span>
  );
}

export function Loading({ label = "Loading" }: { label?: string }) {
  return (
    <div className="muted flex items-center gap-2 py-6 text-sm" role="status">
      <span className="inline-block h-3 w-3 animate-spin rounded-full border-2 border-[var(--series-1)] border-t-transparent" />
      {label}...
    </div>
  );
}

export function ErrorBox({ error, title = "Something went wrong" }: { error: unknown; title?: string }) {
  const message = error instanceof Error ? error.message : String(error);
  return (
    <div className="card border-[var(--sell)] text-sm" role="alert">
      <p className="font-semibold">{title}</p>
      <p className="muted mt-1">{message}</p>
    </div>
  );
}

export function Warnings({ items }: { items: string[] }) {
  if (!items.length) return null;
  return (
    <details className="mt-2 text-xs">
      <summary className="muted cursor-pointer">
        {items.length} data note{items.length > 1 ? "s" : ""}
      </summary>
      <ul className="muted mt-1 list-disc pl-5">
        {items.map((w) => (
          <li key={w}>{w}</li>
        ))}
      </ul>
    </details>
  );
}

export function Stat({ label, value, hint }: { label: string; value: ReactNode; hint?: string }) {
  return (
    <div>
      <div className="muted text-xs">{label}</div>
      <div className="text-lg font-semibold">{value}</div>
      {hint && <div className="muted text-xs">{hint}</div>}
    </div>
  );
}

export function Segmented<T extends string>({
  value,
  options,
  onChange,
  label,
}: {
  value: T;
  options: { value: T; label: string }[];
  onChange: (v: T) => void;
  label: string;
}) {
  return (
    <div role="group" aria-label={label} className="flex w-fit max-w-full overflow-hidden rounded-md border border-[var(--border)] text-sm">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          aria-pressed={value === o.value}
          onClick={() => onChange(o.value)}
          className={`px-3 py-1 ${value === o.value ? "bg-[var(--series-1)] text-white" : "bg-[var(--surface)]"}`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}
