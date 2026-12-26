import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { api, unwrap } from "./client";
import type {
  AnalysisRequest,
  AnalysisRun,
  AnalysisStarted,
  BacktestRequest,
  BacktestResponse,
  ForecastResponse,
  Fundamentals,
  HistoryResponse,
  IndicatorsResponse,
  LatestReports,
  MarketCode,
  MarketProfile,
  NewsResponse,
  PaperTrackRecord,
  Period,
  SearchResult,
  StrategyInfo,
  VolatilityResponse,
} from "./types";

const MINUTE = 60_000;

export type Health = {
  status: string;
  llm_provider: string;
  llm: string | null;
  llm_enabled: boolean;
  llm_note: string | null;
  storage?: string;
};

export function useHealth() {
  return useQuery<Health>({
    queryKey: ["health"],
    queryFn: async () => {
      const response = await fetch("/api/health");
      if (!response.ok) throw new Error("Health check failed");
      return (await response.json()) as Health;
    },
    staleTime: 60_000,
  });
}

export function useProfiles() {
  return useQuery<MarketProfile[]>({
    queryKey: ["profiles"],
    queryFn: async () => unwrap(await api.GET("/api/market/profiles")),
    staleTime: Infinity,
  });
}

export function useHistory(ticker: string, period: Period) {
  return useQuery<HistoryResponse>({
    queryKey: ["history", ticker, period],
    queryFn: async () =>
      unwrap(await api.GET("/api/market/{ticker}/history", { params: { path: { ticker }, query: { period } } })),
    staleTime: 10 * MINUTE,
    placeholderData: keepPreviousData, // refetch keeps the frame
  });
}

export function useIndicators(ticker: string, period: Period) {
  return useQuery<IndicatorsResponse>({
    queryKey: ["indicators", ticker, period],
    queryFn: async () =>
      unwrap(await api.GET("/api/market/{ticker}/indicators", { params: { path: { ticker }, query: { period } } })),
    staleTime: 10 * MINUTE,
    placeholderData: keepPreviousData,
  });
}

export function useVolatility(ticker: string, period: Period = "1y", enabled = true) {
  return useQuery<VolatilityResponse>({
    queryKey: ["volatility", ticker, period],
    queryFn: async () =>
      unwrap(await api.GET("/api/market/{ticker}/volatility", { params: { path: { ticker }, query: { period } } })),
    staleTime: 10 * MINUTE,
    enabled,
    placeholderData: keepPreviousData,
  });
}

export function useForecast(ticker: string) {
  return useQuery<ForecastResponse>({
    queryKey: ["forecast", ticker],
    queryFn: async () => unwrap(await api.GET("/api/market/{ticker}/forecast", { params: { path: { ticker } } })),
    staleTime: 30 * MINUTE,
  });
}

export function useFundamentals(ticker: string) {
  return useQuery<Fundamentals>({
    queryKey: ["fundamentals", ticker],
    queryFn: async () => unwrap(await api.GET("/api/market/{ticker}/fundamentals", { params: { path: { ticker } } })),
    staleTime: 60 * MINUTE,
    retry: false,
  });
}

export function useNews(ticker: string) {
  return useQuery<NewsResponse>({
    queryKey: ["news", ticker],
    queryFn: async () => unwrap(await api.GET("/api/market/{ticker}/news", { params: { path: { ticker } } })),
    staleTime: 15 * MINUTE,
    retry: false,
  });
}

/** Company-name / symbol search (debounce the query in the caller). */
export function useSearch(q: string, market?: MarketCode) {
  return useQuery<SearchResult[]>({
    queryKey: ["search", market ?? "", q.toLowerCase()],
    queryFn: async () => unwrap(await api.GET("/api/market/search", { params: { query: { q, market, limit: 8 } } })),
    enabled: q.length > 0,
    staleTime: 60 * MINUTE,
    retry: false,
  });
}

export function usePaperTrackRecord(market: MarketCode) {
  return useQuery<PaperTrackRecord>({
    queryKey: ["paper", market],
    queryFn: async () => unwrap(await api.GET("/api/paper/{market}", { params: { path: { market } } })),
    staleTime: 5 * MINUTE,
  });
}

export function useStrategies() {
  return useQuery<StrategyInfo[]>({
    queryKey: ["strategies"],
    queryFn: async () => unwrap(await api.GET("/api/backtest/strategies")),
    staleTime: Infinity,
  });
}

export function useBacktest() {
  return useMutation<BacktestResponse, Error, BacktestRequest>({
    mutationFn: async (body) => unwrap(await api.POST("/api/backtest", { body })),
  });
}

export function useStartAnalysis() {
  const client = useQueryClient();
  return useMutation<AnalysisStarted, Error, AnalysisRequest>({
    mutationFn: async (body) => unwrap(await api.POST("/api/analysis", { body })),
    onSuccess: (started) => client.removeQueries({ queryKey: ["analysis", started.run_id] }),
  });
}

/**
 * Newest stored report per ticker, merged across runs, so analyzing one ticker never hides the
 * others' results. Stored on the server, so it survives restarts. Refreshed when a run finishes.
 */
export function useLatestReports(tickers: string[], market?: MarketCode) {
  return useQuery<LatestReports>({
    queryKey: ["latest", market ?? "", ...tickers],
    queryFn: async () =>
      unwrap(await api.GET("/api/analysis/latest", { params: { query: { tickers, market } } })) as LatestReports,
    enabled: tickers.length > 0,
    staleTime: 60_000,
    placeholderData: keepPreviousData,
  });
}

/** Polls the run until it finishes; the SSE stream drives the live view in the meantime. */
export function useAnalysisRun(runId: string | undefined) {
  return useQuery<AnalysisRun>({
    queryKey: ["analysis", runId],
    // openapi-fetch widens tuple fields (decision.entry_zone) to arrays; the schema type is exact
    queryFn: async () =>
      unwrap(await api.GET("/api/analysis/{run_id}", { params: { path: { run_id: runId ?? "" } } })) as AnalysisRun,
    enabled: Boolean(runId),
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      return status === "completed" || status === "failed" ? false : 4000;
    },
    retry: false,
  });
}
