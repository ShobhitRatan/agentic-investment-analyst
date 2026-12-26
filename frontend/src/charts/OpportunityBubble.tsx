import * as d3 from "d3";

import type { Action } from "../api/types";
import { ACTION_LABEL, pct } from "../lib/format";
import { SYMBOL } from "../lib/symbols";
import { ChartFrame } from "./ChartFrame";
import { gridY, styleAxis } from "./axes";
import { D3Chart } from "./D3Chart";
import { MARGIN } from "./theme";

export interface Opportunity {
  symbol: string;
  growth: number; // median projected return over the horizon
  vol: number; // annualized volatility
  confidence: number;
  action: Action;
}

interface Props {
  items: Opportunity[];
  horizon: string;
  onSelect?: (symbol: string) => void;
}

const HEIGHT = 300;
const SHAPE: Record<Action, d3.SymbolType> = { buy: d3.symbolTriangle, sell: d3.symbolTriangle, hold: d3.symbolCircle };

/** Risk / return map: projected median return (x) vs. volatility (y); size = confidence, shape = action. */
export function OpportunityBubble({ items, horizon, onSelect }: Props) {
  const summary = items
    .map((o) => `${o.symbol}: ${ACTION_LABEL[o.action]}, ${pct(o.growth, 1, true)} median ${horizon} return, ${pct(o.vol)} volatility`)
    .join("; ");
  const table = {
    columns: ["Ticker", "Signal", "Confidence", `Median ${horizon} return`, "Volatility"],
    rows: items.map((o) => [o.symbol, ACTION_LABEL[o.action], pct(o.confidence, 0), pct(o.growth, 1, true), pct(o.vol)]),
  };
  return (
    <ChartFrame
      title="Opportunities"
      subtitle={`Projected median ${horizon} return vs. volatility; larger marks = higher confidence`}
      summary={summary}
      table={table}
      legend={(["buy", "hold", "sell"] as Action[]).map((a) => ({
        label: ACTION_LABEL[a],
        color: `var(--${a})`,
        kind: "symbol" as const,
        symbol: a === "buy" ? SYMBOL.up : a === "sell" ? SYMBOL.down : SYMBOL.dot,
      }))}
    >
      <D3Chart
        height={HEIGHT}
        ariaLabel={summary}
        deps={[items, horizon]}
        render={(svg, { width, c, tooltip }) => {
          if (!items.length) return;
          const innerW = width - MARGIN.left - MARGIN.right;
          const xs = items.map((o) => o.growth);
          const pad = Math.max(0.01, (Math.max(...xs) - Math.min(...xs)) * 0.15);
          const x = d3
            .scaleLinear()
            .domain([Math.min(0, ...xs) - pad, Math.max(0, ...xs) + pad])
            .nice()
            .range([MARGIN.left, MARGIN.left + innerW]);
          const y = d3
            .scaleLinear()
            .domain([0, (d3.max(items, (o) => o.vol) ?? 0.5) * 1.15])
            .nice()
            .range([HEIGHT - MARGIN.bottom - 14, MARGIN.top]);
          const xTicks = Math.max(2, Math.min(5, Math.floor(innerW / 60)));
          const xDigits = d3.tickStep(...(x.domain() as [number, number]), xTicks) < 0.01 ? 1 : 0;
          gridY(svg.append("g"), y, MARGIN.left, MARGIN.left + innerW, c, 4);
          styleAxis(
            svg
              .append("g")
              .attr("transform", `translate(${MARGIN.left},0)`)
              .call(d3.axisLeft(y).ticks(4).tickSize(0).tickPadding(6).tickFormat((v) => pct(Number(v), 0))),
            c,
          );
          styleAxis(
            svg
              .append("g")
              .attr("transform", `translate(0,${HEIGHT - MARGIN.bottom - 14})`)
              .call(d3.axisBottom(x).ticks(xTicks).tickSize(0).tickPadding(8).tickFormat((v) => pct(Number(v), xDigits, true))),
            c,
            true,
          );
          svg
            .append("line")
            .attr("x1", x(0))
            .attr("x2", x(0))
            .attr("y1", MARGIN.top)
            .attr("y2", HEIGHT - MARGIN.bottom - 14)
            .attr("stroke", c.axis);
          svg
            .append("text")
            .attr("x", MARGIN.left + innerW)
            .attr("y", HEIGHT - 4)
            .attr("text-anchor", "end")
            .attr("font-size", 11)
            .attr("fill", c.ink2)
            .text(`Median projected ${horizon} return`);
          svg
            .append("text")
            .attr("transform", `translate(12,${MARGIN.top}) rotate(-90)`)
            .attr("text-anchor", "end")
            .attr("font-size", 11)
            .attr("fill", c.ink2)
            .text("Volatility (annualized)");

          // larger (more confident) marks first so smaller ones stay visible on top
          const ordered = [...items].sort((a, b) => b.confidence - a.confidence);
          const g = svg
            .append("g")
            .selectAll("g")
            .data(ordered)
            .join("g")
            .attr("transform", (o) => `translate(${x(o.growth)},${y(o.vol)})`)
            .attr("role", "button")
            .attr("tabindex", 0)
            .attr("aria-label", (o) => `${o.symbol}: ${ACTION_LABEL[o.action]}`)
            .style("cursor", onSelect ? "pointer" : "default")
            .on("click", (_, o) => onSelect?.(o.symbol))
            .on("keydown", (event: KeyboardEvent, o) => {
              if (event.key === "Enter") onSelect?.(o.symbol);
            });
          g.append("circle").attr("r", 16).attr("fill", "transparent"); // hit target
          g.append("path")
            .attr("d", (o) => d3.symbol(SHAPE[o.action], 80 + 420 * o.confidence)() ?? "")
            .attr("transform", (o) => (o.action === "sell" ? "rotate(180)" : ""))
            .attr("fill", (o) => c.action[o.action])
            .attr("stroke", c.surface)
            .attr("stroke-width", 2);
          // direct labels; a label that would collide moves down and keeps a leader line to its mark
          const placed: { x: number; y: number; w: number }[] = [];
          const labels = svg.append("g").attr("pointer-events", "none");
          for (const o of [...items].sort((a, b) => y(a.vol) - y(b.vol))) {
            const mx = x(o.growth);
            const my = y(o.vol);
            const w = o.symbol.length * 6.5 + 4;
            let lx = mx + 12;
            let ly = my - 10;
            const hits = (p: { x: number; y: number; w: number }) => Math.abs(p.y - ly) < 13 && lx < p.x + p.w && p.x < lx + w;
            while (placed.some(hits)) ly += 14;
            if (lx + w > MARGIN.left + innerW) lx = mx - 12 - w;
            placed.push({ x: lx, y: ly, w });
            if (ly !== my - 10) {
              labels
                .append("line")
                .attr("x1", mx)
                .attr("y1", my)
                .attr("x2", lx < mx ? lx + w : lx)
                .attr("y2", ly - 4)
                .attr("stroke", c.ink2)
                .attr("stroke-width", 1);
            }
            labels.append("text").attr("x", lx).attr("y", ly).attr("font-size", 11).attr("fill", c.ink).text(o.symbol);
          }
          g.on("pointermove", (event: PointerEvent, o) => {
            const [mx, my] = d3.pointer(event, svg.node());
            tooltip.show(mx, my, o.symbol, [
              { value: ACTION_LABEL[o.action], label: `confidence ${pct(o.confidence, 0)}`, color: c.action[o.action] },
              { value: pct(o.growth, 1, true), label: `median ${horizon} return` },
              { value: pct(o.vol), label: "volatility" },
            ]);
          }).on("pointerleave", () => tooltip.hide());
        }}
      />
    </ChartFrame>
  );
}
