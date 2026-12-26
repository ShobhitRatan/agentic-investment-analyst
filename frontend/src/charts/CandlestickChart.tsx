import * as d3 from "d3";

import type { Action, Regime } from "../api/types";
import { compact, date, money, REGIME_LABEL } from "../lib/format";
import { SYMBOL } from "../lib/symbols";
import { ChartFrame } from "./ChartFrame";
import { gridY, styleAxis } from "./axes";
import { D3Chart, type TooltipRow } from "./D3Chart";
import { hoverBus } from "./hover";
import { MARGIN_RIGHT_AXIS as MARGIN } from "./theme";

export interface Candle {
  date: Date;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface SignalMarker {
  date: Date;
  action: Action;
  confidence: number;
}

interface Props {
  bars: Candle[];
  sma50?: (number | null)[];
  sma200?: (number | null)[];
  regimes?: (Regime | null)[];
  signals?: SignalMarker[];
  currencySymbol: string;
  /** visible index range [start, end] (inclusive); controlled so the indicator panel can share it */
  domain: [number, number];
  onDomainChange: (domain: [number, number]) => void;
}

const PRICE_H = 260;
const GAP = 8;
const VOL_H = 60;
const STRIP_H = 8;
const OVERVIEW_H = 36;
const HEIGHT = MARGIN.top + PRICE_H + GAP + VOL_H + GAP + STRIP_H + 24 + OVERVIEW_H + 20;

/**
 * Candles with SMA overlays, signal markers, a volume panel (own y scale, same x), a volatility
 * regime strip aligned on the same x, and an overview with brush-to-zoom. Hollow up candles and
 * filled down candles keep direction readable without color.
 */
export function CandlestickChart(props: Props) {
  const { bars, sma50, sma200, regimes, signals = [], currencySymbol, domain } = props;
  const last = bars[bars.length - 1];
  const first = bars[0];
  const summary =
    last && first
      ? `Daily prices from ${date(first.date)} to ${date(last.date)}. Last close ${money(last.close, currencySymbol)}.`
      : "No price data.";
  const table = {
    columns: ["Date", "Open", "High", "Low", "Close", "Volume"],
    rows: bars
      .slice(-120)
      .reverse()
      .map((b) => [
        date(b.date),
        money(b.open, currencySymbol),
        money(b.high, currencySymbol),
        money(b.low, currencySymbol),
        money(b.close, currencySymbol),
        compact(b.volume),
      ]),
  };

  return (
    <ChartFrame
      title="Price"
      subtitle="Daily candles (hollow = up, filled = down), volume and volatility regime. Drag on the overview to zoom."
      summary={summary}
      table={table}
      legend={[
        { label: "SMA 50", color: "var(--series-1)" },
        { label: "SMA 200", color: "var(--series-2)" },
        { label: "Buy signal", color: "var(--buy)", kind: "symbol", symbol: SYMBOL.up },
        { label: "Sell signal", color: "var(--sell)", kind: "symbol", symbol: SYMBOL.down },
      ]}
    >
      <D3Chart
        height={HEIGHT}
        ariaLabel={summary}
        deps={[bars, sma50, sma200, regimes, signals, domain[0], domain[1], currencySymbol]}
        render={(svg, { width, c, tooltip }) => {
          if (bars.length < 2) return;
          const [i0, i1] = domain;
          const innerW = width - MARGIN.left - MARGIN.right;
          const x = d3
            .scaleLinear()
            .domain([i0 - 0.5, i1 + 0.5])
            .range([MARGIN.left, MARGIN.left + innerW]);
          const visible = bars.slice(i0, i1 + 1);
          const lows = visible.map((b) => b.low);
          const highs = visible.map((b) => b.high);
          for (const s of [sma50, sma200]) {
            for (const v of s?.slice(i0, i1 + 1) ?? []) {
              if (v != null) {
                lows.push(v);
                highs.push(v);
              }
            }
          }
          const yTop = MARGIN.top;
          const y = d3
            .scaleLinear()
            .domain([d3.min(lows) ?? 0, d3.max(highs) ?? 1])
            .nice()
            .range([yTop + PRICE_H, yTop]);
          const volTop = yTop + PRICE_H + GAP;
          const yVol = d3
            .scaleLinear()
            .domain([0, d3.max(visible, (b) => b.volume) ?? 1])
            .range([volTop + VOL_H, volTop]);
          const stripTop = volTop + VOL_H + GAP;
          const overviewTop = stripTop + STRIP_H + 24;

          const clipId = `clip-${Math.random().toString(36).slice(2)}`;
          svg
            .append("clipPath")
            .attr("id", clipId)
            .append("rect")
            .attr("x", MARGIN.left)
            .attr("y", 0)
            .attr("width", innerW)
            .attr("height", stripTop + STRIP_H);

          // grid + axes
          gridY(svg.append("g"), y, MARGIN.left, MARGIN.left + innerW, c);
          const yAxis = svg
            .append("g")
            .attr("transform", `translate(${MARGIN.left + innerW},0)`)
            .call(
              d3
                .axisRight(y)
                .ticks(5)
                .tickSize(0)
                .tickPadding(6)
                .tickFormat((v) => money(Number(v), currencySymbol, 0)),
            );
          styleAxis(yAxis, c);
          const volAxis = svg
            .append("g")
            .attr("transform", `translate(${MARGIN.left + innerW},0)`)
            .call(
              d3
                .axisRight(yVol)
                .ticks(2)
                .tickSize(0)
                .tickPadding(6)
                .tickFormat((v) => compact(Number(v))),
            );
          styleAxis(volAxis, c);
          const tickIdx = x.ticks(Math.max(2, Math.floor(innerW / 110))).filter((t) => Number.isInteger(t) && bars[t] && x(t) > 40);
          const xAxis = svg
            .append("g")
            .attr("transform", `translate(0,${stripTop + STRIP_H})`)
            .call(
              d3
                .axisBottom(x)
                .tickValues(tickIdx)
                .tickSize(0)
                .tickPadding(6)
                .tickFormat((t) => {
                  const b = bars[Number(t)];
                  return b ? d3.timeFormat("%b %d, %Y")(b.date) : "";
                }),
            );
          styleAxis(xAxis, c);

          const plot = svg.append("g").attr("clip-path", `url(#${clipId})`);
          const step = innerW / Math.max(1, i1 - i0 + 1);
          const bodyW = Math.max(1, Math.min(24, step * 0.7));

          // volume (recessive)
          plot
            .append("g")
            .selectAll("rect")
            .data(visible)
            .join("rect")
            .attr("x", (_, k) => x(i0 + k) - bodyW / 2)
            .attr("y", (b) => yVol(b.volume))
            .attr("width", bodyW)
            .attr("height", (b) => volTop + VOL_H - yVol(b.volume))
            .attr("fill", c.axis);

          // candles
          const candles = plot
            .append("g")
            .selectAll("g")
            .data(visible)
            .join("g")
            .attr("transform", (_, k) => `translate(${x(i0 + k)},0)`);
          candles
            .append("line")
            .attr("y1", (b) => y(b.high))
            .attr("y2", (b) => y(b.low))
            .attr("stroke", (b) => (b.close >= b.open ? c.up : c.down))
            .attr("stroke-width", 1);
          candles
            .append("rect")
            .attr("x", -bodyW / 2)
            .attr("width", bodyW)
            .attr("y", (b) => y(Math.max(b.open, b.close)))
            .attr("height", (b) => Math.max(1, Math.abs(y(b.open) - y(b.close))))
            .attr("fill", (b) => (b.close >= b.open ? c.surface : c.down))
            .attr("stroke", (b) => (b.close >= b.open ? c.up : c.down))
            .attr("stroke-width", 1);

          // SMA overlays (2px lines)
          const smaLine = d3
            .line<number | null>()
            .defined((v) => v != null)
            .x((_, k) => x(i0 + k))
            .y((v) => y(v ?? 0));
          [sma50, sma200].forEach((s, k) => {
            if (!s) return;
            plot
              .append("path")
              .datum(s.slice(i0, i1 + 1))
              .attr("d", smaLine)
              .attr("fill", "none")
              .attr("stroke", c.series[k] ?? c.ink2)
              .attr("stroke-width", 2)
              .attr("stroke-linejoin", "round")
              .attr("stroke-linecap", "round");
          });

          // signal markers: up triangle under the low (buy), down triangle over the high (sell)
          const indexOf = new Map(bars.map((b, i) => [b.date.getTime(), i]));
          for (const s of signals) {
            const i = indexOf.get(s.date.getTime());
            const bar = i === undefined ? undefined : bars[i];
            if (i === undefined || !bar || i < i0 || i > i1 || s.action === "hold") continue;
            const size = 60 + 140 * Math.max(0, Math.min(1, s.confidence));
            const buy = s.action === "buy";
            plot
              .append("path")
              .attr("d", d3.symbol(d3.symbolTriangle, size)())
              .attr(
                "transform",
                `translate(${x(i)},${buy ? y(bar.low) + 12 : y(bar.high) - 12}) rotate(${buy ? 0 : 180})`,
              )
              .attr("fill", buy ? c.action.buy : c.action.sell)
              .attr("stroke", c.surface)
              .attr("stroke-width", 2);
          }

          // regime strip (same x scale)
          if (regimes) {
            plot
              .append("g")
              .selectAll("rect")
              .data(regimes.slice(i0, i1 + 1))
              .join("rect")
              .attr("x", (_, k) => x(i0 + k) - step / 2)
              .attr("width", step + 0.5)
              .attr("y", stripTop)
              .attr("height", STRIP_H)
              .attr("fill", (r) => (r ? c.regime[r] : c.grid));
          }

          // crosshair + tooltip
          const cross = svg.append("g").attr("pointer-events", "none");
          const drawCross = (i: number | null) => {
            cross.selectAll("*").remove();
            if (i === null || i < i0 || i > i1) return;
            cross
              .append("line")
              .attr("x1", x(i))
              .attr("x2", x(i))
              .attr("y1", yTop)
              .attr("y2", stripTop + STRIP_H)
              .attr("stroke", c.ink2)
              .attr("stroke-width", 1);
          };
          drawCross(hoverBus.getState().index);
          const unsubscribe = hoverBus.subscribe((s) => drawCross(s.index));
          svg
            .append("rect")
            .attr("x", MARGIN.left)
            .attr("y", yTop)
            .attr("width", innerW)
            .attr("height", stripTop + STRIP_H - yTop)
            .attr("fill", "transparent")
            .on("pointermove", (event: PointerEvent) => {
              const [mx, my] = d3.pointer(event);
              const i = Math.max(i0, Math.min(i1, Math.round(x.invert(mx))));
              const b = bars[i];
              if (!b) return;
              hoverBus.getState().setIndex(i);
              const rows: TooltipRow[] = [
                { value: money(b.close, currencySymbol), label: "close" },
                { value: `${money(b.open, currencySymbol)} / ${money(b.high, currencySymbol)} / ${money(b.low, currencySymbol)}`, label: "open / high / low" },
                { value: compact(b.volume), label: "volume" },
              ];
              const s50 = sma50?.[i];
              const s200 = sma200?.[i];
              if (s50 != null) rows.push({ value: money(s50, currencySymbol), label: "SMA 50", color: c.series[0] });
              if (s200 != null) rows.push({ value: money(s200, currencySymbol), label: "SMA 200", color: c.series[1] });
              const r = regimes?.[i];
              if (r) rows.push({ value: REGIME_LABEL[r], label: "volatility regime" });
              tooltip.show(mx, my, date(b.date), rows);
            })
            .on("pointerleave", () => {
              hoverBus.getState().setIndex(null);
              tooltip.hide();
            });

          // overview + brush
          const xo = d3
            .scaleLinear()
            .domain([0, bars.length - 1])
            .range([MARGIN.left, MARGIN.left + innerW]);
          const yo = d3
            .scaleLinear()
            .domain(d3.extent(bars, (b) => b.close) as [number, number])
            .range([overviewTop + OVERVIEW_H, overviewTop]);
          svg
            .append("path")
            .datum(bars)
            .attr(
              "d",
              d3
                .area<Candle>()
                .x((_, i) => xo(i))
                .y0(overviewTop + OVERVIEW_H)
                .y1((b) => yo(b.close)),
            )
            .attr("fill", c.series[0])
            .attr("fill-opacity", 0.1);
          svg
            .append("path")
            .datum(bars)
            .attr(
              "d",
              d3
                .line<Candle>()
                .x((_, i) => xo(i))
                .y((b) => yo(b.close)),
            )
            .attr("fill", "none")
            .attr("stroke", c.series[0])
            .attr("stroke-width", 1);
          const brush = d3
            .brushX()
            .extent([
              [MARGIN.left, overviewTop],
              [MARGIN.left + innerW, overviewTop + OVERVIEW_H],
            ])
            .on("end", (event: d3.D3BrushEvent<unknown>) => {
              if (!event.sourceEvent) return; // programmatic move
              const sel = event.selection as [number, number] | null;
              if (!sel) {
                props.onDomainChange([0, bars.length - 1]);
                return;
              }
              const a = Math.max(0, Math.round(xo.invert(sel[0])));
              const b = Math.min(bars.length - 1, Math.round(xo.invert(sel[1])));
              if (b - a >= 5) props.onDomainChange([a, b]);
            });
          const brushG = svg.append("g").call(brush);
          brushG.call(brush.move, [xo(i0), xo(i1)]);
          brushG.selectAll(".selection").attr("fill", c.series[0]).attr("fill-opacity", 0.12).attr("stroke", c.series[0]);
          return unsubscribe;
        }}
      />
      {regimes && <RegimeKey />}
    </ChartFrame>
  );
}

function RegimeKey() {
  const items: Regime[] = ["low", "normal", "high", "crisis"];
  return (
    <ul className="mt-1 flex flex-wrap gap-3 text-xs" aria-label="Volatility regime key">
      {items.map((r) => (
        <li key={r} className="muted flex items-center gap-1">
          <span aria-hidden className="inline-block h-2 w-4 rounded-sm" style={{ background: `var(--regime-${r})` }} />
          {REGIME_LABEL[r]} volatility
        </li>
      ))}
    </ul>
  );
}
