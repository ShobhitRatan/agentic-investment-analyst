import type { components, paths } from "./schema";

type S = components["schemas"];
export type ChatRequest = S["ChatRequest"];
export type ChatReply = S["ChatReply"];
export type FundHolder = S["FundHolder"];
export type FundHolders = S["FundHoldersOut"];
export type FundsOverview = S["FundsOverview"];
export type FundDetail = S["FundDetail"];
export type StockMove = S["StockMove"];

export type MarketCode = "US" | "IN";
export type Period = NonNullable<NonNullable<paths["/api/market/{ticker}/history"]["get"]["parameters"]["query"]>["period"]>;
export type Horizon = S["AnalysisRequest"]["horizon"] & string;
export type RiskProfile = S["AnalysisRequest"]["risk_profile"] & string;
export type Action = "buy" | "hold" | "sell";
export type Regime = "low" | "normal" | "high" | "crisis";

export type MarketProfile = S["MarketProfileOut"];
export type HistoryResponse = S["HistoryResponse"];
export type Bar = S["Bar"];
export type IndicatorsResponse = S["IndicatorsResponse"];
export type VolatilityResponse = S["VolatilityResponse"];
export type ConePoint = S["ConePoint"];
export type ForecastResponse = S["ForecastResponse"];
export type GrowthBand = S["GrowthBandOut"];
export type VolOutlook = S["VolOutlookOut"];
export type Fundamentals = S["Fundamentals"];
export type NewsResponse = S["NewsResponse"];
export type SearchResult = S["SearchResult"];
export type StrategyInfo = S["StrategyOut"];
export type BacktestRequest = S["BacktestRequest"];
export type BacktestResponse = S["BacktestResponse"];
export type PaperTrackRecord = S["PaperTrackRecord"];
export type Portfolio = S["PortfolioOut"];
export type Screen = S["Screen"];
export type ScreenVerdict = S["ScreenBrief"]["verdict"];
export type PortfolioPeriod = S["PeriodResult"];
export type Metrics = S["MetricsOut"];
export type AnalysisRequest = S["AnalysisRequest"];
export type AnalysisStarted = S["AnalysisStarted"];
export type AnalysisRun = S["AnalysisRunOut"];
export type AnalysisReport = S["AnalysisReport"];
export type PortfolioSummary = S["PortfolioSummary"];
export type LatestReports = S["LatestReportsOut"];
export type LatestReport = S["LatestReport"];

/** Server-Sent Event from GET /api/analysis/{run_id}/stream (not part of the OpenAPI schema). */
export type AgentEventType =
  | "run_started"
  | "node_started"
  | "node_finished"
  | "node_failed"
  | "ticker_finished"
  | "ticker_failed"
  | "portfolio"
  | "final";

export interface AgentEvent {
  seq: number;
  run_id: string;
  type: AgentEventType;
  ticker: string | null;
  node: string | null;
  ts: string;
  payload: Record<string, unknown>;
}

export const AGENT_EVENT_TYPES: AgentEventType[] = [
  "run_started",
  "node_started",
  "node_finished",
  "node_failed",
  "ticker_finished",
  "ticker_failed",
  "portfolio",
  "final",
];
