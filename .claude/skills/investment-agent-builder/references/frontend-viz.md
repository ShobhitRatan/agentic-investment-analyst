# Frontend & D3 visualization spec

## React ↔ D3 integration pattern

React owns component lifecycle and layout; D3 owns scales, axes, shapes, and transitions inside one `<svg>`.
Never let both React and D3 render the same elements.

```tsx
// src/charts/useD3.ts
import { useEffect, useRef } from "react";
import * as d3 from "d3";

export function useD3<T>(
  render: (svg: d3.Selection<SVGSVGElement, unknown, null, undefined>, size: { width: number; height: number }) => void,
  deps: T[],
) {
  const ref = useRef<SVGSVGElement>(null);
  useEffect(() => {
    if (!ref.current) return;
    const el = ref.current;
    const draw = () => {
      const { width, height } = el.getBoundingClientRect();
      render(d3.select(el), { width, height });
    };
    const ro = new ResizeObserver(draw);
    ro.observe(el);
    draw();
    return () => ro.disconnect();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return ref;
}
```

- Use `selection.join()` for enter/update/exit; keep transitions ≤ 300 ms.
- Each chart file exports one component with typed props, e.g. `CandlestickChart({ data, signals, height })`.
- Shared: `src/charts/theme.ts` (colors from CSS variables so dark mode works), `tooltip.ts`, `axes.ts`.
- Margins convention: `{ top: 16, right: 48, bottom: 28, left: 56 }`.
- Large series (> 5k points): downsample (LTTB) before drawing, or render to `<canvas>`.

## Required charts

| Component | Data | Encoding / interactions |
|---|---|---|
| `CandlestickChart` | OHLCV + `signals[]` (date, action, confidence) | Candles + volume bars (separate y), SMA50/200 overlays, ▲ buy / ▼ sell markers sized by confidence, brush-to-zoom with a mini overview, crosshair tooltip |
| `VolatilityCone` | realized vol percentiles per window (10/20/60/120/252d) + current + GARCH forecast | Shaded min–max and 25–75 bands, line for current, dashed line for forecast |
| `VolRegimeStrip` | daily regime labels | Thin color band under the price chart aligned on the same x scale |
| `ForecastFanChart` | historical price + p10/p50/p90 paths for 1M/3M/12M | Nested confidence bands fading outward, median line, horizon toggle, labels for projected CAGR |
| `SignalProbabilityChart` | daily P(buy/hold/sell) | Stacked area (0–1), threshold lines |
| `IndicatorPanel` | RSI, MACD, Bollinger %B | Small multiples sharing x scale with the main chart (synced crosshair) |
| `FundamentalsRadar` | normalized metric z-scores vs. sector | Radar with sector average overlay |
| `CorrelationHeatmap` | watchlist correlation matrix | Diverging color scale (−1..1), sortable by cluster |
| `EquityCurveChart` | strategy vs. benchmark equity + drawdown | Two-panel: log-scale equity, underwater drawdown area |
| `AgentTimeline` | SSE events | Graph of agent nodes (D3 force or fixed DAG layout) lighting up as they finish; click a node to see its structured output and summary |
| `OpportunityBubble` (dashboard) | per ticker: projected growth (x), volatility (y), confidence (size), action (color) | Risk/return scatter, click-through to ticker detail |

## Visual rules

- Buy = green, sell = red, hold = neutral gray. Also use shape (▲▼●) so color-blind users can tell them apart.
- Always label units (%, annualized, $) and the as-of date.
- Show uncertainty: forecasts are bands, never single lines alone.
- Every chart has an `aria-label` summary and a "view as table" fallback.
- Disclaimer component (`<Disclaimer />`) under every recommendation card.

## State & data fetching

- TanStack Query for server state (`useHistory(ticker)`, `useAnalysis(runId)`, `useBacktest(params)`).
- SSE hook `useAnalysisStream(runId)` built on `EventSource`, which appends events to a Zustand store
  that `AgentTimeline` reads.
- Zustand for UI state only (selected ticker, horizon, theme, date range).
