# Investment Analysis Agent - frontend

React 19 + TypeScript (strict) + Vite, D3 v7 for every chart, TanStack Query for server data,
Zustand for UI state, Tailwind CSS v4.

## Run

```powershell
# 1. backend (from ../backend, conda env active)
uvicorn app.main:app --reload --port 8000

# 2. frontend
npm install
npm run dev          # http://localhost:5173 (proxies /api to :8000)
```

Set `VITE_API_URL` to call a backend on another origin instead of the dev proxy.

## Scripts

| Script | What it does |
| --- | --- |
| `npm run dev` / `build` / `preview` | Vite |
| `npm run typecheck` | `tsc -b --noEmit` |
| `npm run lint` | oxlint |
| `npm test` | Vitest + Testing Library (jsdom) |
| `npm run gen:api` | Regenerate `src/api/schema.d.ts` from `../backend/openapi.json` |

After changing a backend schema: `python scripts/export_openapi.py` (in `backend/`), then
`npm run gen:api`. The generator runs through `npx` with its own TypeScript 5 because
openapi-typescript does not support TypeScript 7 yet; the generated file is committed.

## Pages

- **Dashboard** (`/`, `/?run=<id>` links to a run): market regime banner, watchlist cards, start an
  agent run, live agent graphs, opportunity map, ranked table, correlation heatmap.
- **Ticker** (`/ticker/AAPL`): candles + SMA + volume + volatility regime strip with brush zoom,
  indicators on the same x axis (synced crosshair), volatility cone with GARCH forecast, projected
  range fan, model probabilities, fundamentals, and an on-demand agent run with clickable nodes.
- **Backtest**: strategy vs. buy-and-hold vs. index (log equity + drawdown), metrics, trades.
- **Settings**: market, risk profile, horizon, theme.

## Chart rules (see `.claude/skills/investment-agent-builder/references/frontend-viz.md`)

- D3 draws only inside the `<svg>` of `D3Chart`; React owns everything else.
- Colors come from CSS variables in `src/index.css` (validated light and dark palettes); buy / sell
  always pair color with a shape and a label; up candles are hollow.
- Every chart has an accessible summary, a tooltip, and a "View as table" fallback.
- Non-ASCII glyphs live only in `src/lib/symbols.ts`, written as `\u` escapes.
