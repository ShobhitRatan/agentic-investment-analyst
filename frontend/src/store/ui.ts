import { create } from "zustand";
import { persist } from "zustand/middleware";

import type { Horizon, MarketCode, RiskProfile } from "../api/types";

export type Theme = "light" | "dark";

const DEFAULT_WATCHLISTS: Record<MarketCode, string[]> = {
  US: ["AAPL", "MSFT", "NVDA", "JPM", "XOM"],
  IN: ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ITC.NS"],
};

export interface RecentRun {
  runId: string;
  tickers: string[];
  startedAt: string;
}

const MAX_RECENT_RUNS = 6;

interface UiState {
  market: MarketCode;
  theme: Theme;
  riskProfile: RiskProfile;
  horizon: Horizon;
  watchlists: Record<MarketCode, string[]>;
  recentRuns: Record<MarketCode, RecentRun[]>; // newest first; results themselves are stored server-side
  setMarket: (m: MarketCode) => void;
  setTheme: (t: Theme) => void;
  setRiskProfile: (r: RiskProfile) => void;
  setHorizon: (h: Horizon) => void;
  addTicker: (m: MarketCode, ticker: string) => void;
  removeTicker: (m: MarketCode, ticker: string) => void;
  addRun: (m: MarketCode, run: RecentRun) => void;
  dismissRun: (m: MarketCode, runId: string) => void;
}

function initialTheme(): Theme {
  if (typeof window === "undefined" || !window.matchMedia) return "light";
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

/** UI state only (server data lives in TanStack Query). Persisted to localStorage. */
export const useUi = create<UiState>()(
  persist(
    (set) => ({
      market: "US",
      theme: initialTheme(),
      riskProfile: "moderate",
      horizon: "3M",
      watchlists: DEFAULT_WATCHLISTS,
      recentRuns: { US: [], IN: [] },
      setMarket: (market) => set({ market }),
      setTheme: (theme) => set({ theme }),
      setRiskProfile: (riskProfile) => set({ riskProfile }),
      setHorizon: (horizon) => set({ horizon }),
      addTicker: (m, ticker) =>
        set((s) => {
          const t = ticker.trim().toUpperCase();
          if (!t || s.watchlists[m].includes(t)) return s;
          return { watchlists: { ...s.watchlists, [m]: [...s.watchlists[m], t] } };
        }),
      removeTicker: (m, ticker) =>
        set((s) => ({ watchlists: { ...s.watchlists, [m]: s.watchlists[m].filter((t) => t !== ticker) } })),
      addRun: (m, run) =>
        set((s) => ({
          recentRuns: {
            ...s.recentRuns,
            [m]: [run, ...s.recentRuns[m].filter((r) => r.runId !== run.runId)].slice(0, MAX_RECENT_RUNS),
          },
        })),
      dismissRun: (m, runId) =>
        set((s) => ({ recentRuns: { ...s.recentRuns, [m]: s.recentRuns[m].filter((r) => r.runId !== runId) } })),
    }),
    {
      name: "invest-agent-ui",
      version: 2,
      // v1 kept one `lastRun` id per market; results now come from the server's latest reports
      migrate: (persisted) => {
        const old = (persisted ?? {}) as Partial<UiState> & { lastRun?: unknown };
        delete old.lastRun;
        return { ...old, recentRuns: { US: [], IN: [] } } as UiState;
      },
    },
  ),
);
