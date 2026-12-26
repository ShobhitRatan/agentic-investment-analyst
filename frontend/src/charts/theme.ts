import type { Action, Regime } from "../api/types";

/** Read a CSS custom property from <html> (so charts follow the light/dark theme). */
export function token(name: string): string {
  if (typeof document === "undefined") return "#888888";
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || "#888888";
}

export interface ChartColors {
  surface: string;
  ink: string;
  ink2: string;
  grid: string;
  axis: string;
  series: [string, string, string];
  up: string;
  down: string;
  action: Record<Action, string>;
  regime: Record<Regime, string>;
  divNeg: string;
  divMid: string;
  divPos: string;
}

export function colors(): ChartColors {
  return {
    surface: token("--surface"),
    ink: token("--ink"),
    ink2: token("--ink-2"),
    grid: token("--grid"),
    axis: token("--axis"),
    series: [token("--series-1"), token("--series-2"), token("--series-3")],
    up: token("--up"),
    down: token("--down"),
    action: { buy: token("--buy"), hold: token("--hold"), sell: token("--sell") },
    regime: {
      low: token("--regime-low"),
      normal: token("--regime-normal"),
      high: token("--regime-high"),
      crisis: token("--regime-crisis"),
    },
    divNeg: token("--div-neg"),
    divMid: token("--div-mid"),
    divPos: token("--div-pos"),
  };
}

/** Margins: room for value labels only on the side that has them, so phones keep a wide plot. */
export const MARGIN = { top: 16, right: 20, bottom: 28, left: 56 } as const; // value axis on the left
export const MARGIN_RIGHT_AXIS = { ...MARGIN, right: 56, left: 8 } as const;

export const FONT = { tick: 11, label: 12 } as const;
