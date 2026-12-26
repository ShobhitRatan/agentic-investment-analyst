import type { Action, Regime } from "../api/types";
import { SYMBOL } from "./symbols";

type Num = number | null | undefined;

const isNum = (v: Num): v is number => typeof v === "number" && Number.isFinite(v);

/** 0.231 -> "23.1%". `signed` adds a + for positive values. */
export function pct(v: Num, digits = 1, signed = false): string {
  if (!isNum(v)) return SYMBOL.dash;
  const s = `${(v * 100).toFixed(digits)}%`;
  return signed && v > 0 ? `+${s}` : s;
}

export function num(v: Num, digits = 2, signed = false): string {
  if (!isNum(v)) return SYMBOL.dash;
  const s = v.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
  return signed && v > 0 ? `+${s}` : s;
}

/** Price with the market's own currency symbol ("$" or the rupee sign from the API). */
export function money(v: Num, symbol: string, digits = 2): string {
  if (!isNum(v)) return SYMBOL.dash;
  return `${v < 0 ? "-" : ""}${symbol}${Math.abs(v).toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })}`;
}

/** Turn an all-caps filing name into a readable company name. Mixed-case names stay as they are. */
export function displayName(name: string): string {
  if (!name || name !== name.toUpperCase() || !/[A-Z]/.test(name)) return name;
  // A bare ticker is not a filing name. Title case would turn DIVISLAB.NS into Divislab.Ns.
  if (!name.includes(" ") && /^[A-Z0-9.-]+$/.test(name)) return name;
  return name
    .toLowerCase()
    .replace(/\b([a-z])/g, (letter) => letter.toUpperCase())
    .replace(/\bInc\b(?![./])/g, "Inc.")
    .replace(/\bCorp\b(?![./])/g, "Corp.")
    .replace(/\bLtd\b(?![./])/g, "Ltd.")
    .replace(/\bCo\b(?![./])/g, "Co.")
    .replace(/\/([A-Za-z]{2})$/, (_, state: string) => `/${state.toUpperCase()}`);
}

/** 1284 -> "1,284", 12900 -> "12.9K", 4.2e6 -> "4.2M". */
export function compact(v: Num): string {
  if (!isNum(v)) return SYMBOL.dash;
  return new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: v >= 1e12 ? 2 : 1 }).format(v);
}

export function date(value: string | Date | null | undefined): string {
  if (!value) return SYMBOL.dash;
  const d = typeof value === "string" ? new Date(`${value.slice(0, 10)}T00:00:00`) : value;
  return d.toLocaleDateString("en-US", { year: "numeric", month: "short", day: "numeric" });
}

/** An instant (ISO timestamp) in the viewer's local time, e.g. "Dec 5, 2:41 PM". */
export function dateTime(value: string | null | undefined): string {
  if (!value) return SYMBOL.dash;
  return new Date(value).toLocaleString("en-US", { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
}

/** "2026-12-04" -> local Date at midnight (dates from the API are exchange dates, not instants). */
export function parseDate(value: string): Date {
  return new Date(`${value.slice(0, 10)}T00:00:00`);
}

export const ACTION_LABEL: Record<Action, string> = { buy: "Buy", hold: "Hold", sell: "Sell" };
export const ACTION_SYMBOL: Record<Action, string> = { buy: SYMBOL.up, hold: SYMBOL.dot, sell: SYMBOL.down };
export const ACTION_COLOR_VAR: Record<Action, string> = { buy: "--buy", hold: "--hold", sell: "--sell" };

export const REGIME_LABEL: Record<Regime, string> = {
  low: "Low",
  normal: "Normal",
  high: "High",
  crisis: "Crisis",
};

export function isAction(v: unknown): v is Action {
  return v === "buy" || v === "hold" || v === "sell";
}

export function isRegime(v: unknown): v is Regime {
  return v === "low" || v === "normal" || v === "high" || v === "crisis";
}
