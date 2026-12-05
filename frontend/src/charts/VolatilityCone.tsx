import * as d3 from "d3";

import type { ConePoint } from "../api/types";
import { pct } from "../lib/format";
import { ChartFrame } from "./ChartFrame";
import { gridY, styleAxis } from "./axes";
import { D3Chart, type TooltipRow } from "./D3Chart";
import { MARGIN } from "./theme";

interface Props {
  cone: ConePoint[];
  /** GARCH average annualized vol over the next N sessions, keyed by N ("21", "63", "252") */
  forecast?: Record<string, number> | null;
}

const HEIGHT = 240;

/** Where today's realized volatility sits within its own history, per window length. */
export function VolatilityCone({ cone, forecast }: Props) {
  const rows = [...cone].sort((a, b) => a.window - b.window);
  // GARCH horizons (21 / 63 / 252 sessions) drawn at the nearest cone window (20 / 60 / 252)
  const fcByWindow = new Map<number, { horizon: number; vol: number }>();
  for (const [key, vol] of Object.entries(forecast ?? {})) {
    const horizon = Number(key);
    const nearest = d3.least(rows, (r) => Math.abs(r.window - horizon));
    if (nearest && Number.isFinite(vol)) fcByWindow.set(nearest.window, { horizon, vol });
  }
  const fc = rows
    .filter((r) => fcByWindow.has(r.window))
    .map((r) => ({ window: r.window, vol: fcByWindow.get(r.window)?.vol ?? 0 }));
  const current = rows.find((r) => r.window === 20) ?? rows[0];
  const summary = current
    ? `Current 20-day volatility ${pct(current.current)} versus a historical median of ${pct(current.median)} (range ${pct(current.min)} to ${pct(current.max)}).`
    : "No volatility history.";
  const table = {
    columns: ["Window (sessions)", "Min", "25th pct", "Median", "75th pct", "Max", "Current", "GARCH forecast"],
    rows: rows.map((r) => [
      r.window,
      pct(r.min),
      pct(r.p25),
      pct(r.median),
      pct(r.p75),
      pct(r.max),
      pct(r.current),
      pct(fcByWindow.get(r.window)?.vol),
    ]),
  };
  return (
    <ChartFrame
      title="Volatility cone"
      subtitle="Annualized realized volatility by window: historical range, middle 50%, today, and the GARCH forecast"
      summary={summary}
      table={table}
      legend={[
        { label: "Min to max", color: "var(--series-1)", kind: "rect" },
        { label: "Today", color: "var(--series-1)" },
        { label: "Median", color: "var(--ink-2)" },
        ...(fc.length ? [{ label: "GARCH forecast", color: "var(--series-2)", kind: "dashed" as const }] : []),
      ]}
    >
      <D3Chart
        height={HEIGHT}
        ariaLabel={summary}
        deps={[cone, forecast]}
        render={(svg, { width, c, tooltip }) => {
          if (rows.length < 2) return;
          const innerW = width - MARGIN.left - MARGIN.right;
          const x = d3
            .scalePoint<number>()
            .domain(rows.map((r) => r.window))
            .range([MARGIN.left, MARGIN.left + innerW])
            .padding(0.3);
          const maxV = d3.max([...rows.map((r) => Math.max(r.max, r.current ?? 0)), ...fc.map((f) => f.vol)]) ?? 1;
          const y = d3
            .scaleLinear()
            .domain([0, maxV])
            .nice()
            .range([HEIGHT - MARGIN.bottom, MARGIN.top]);
          gridY(svg.append("g"), y, MARGIN.left, MARGIN.left + innerW, c);
          styleAxis(
            svg
              .append("g")
              .attr("transform", `translate(${MARGIN.left},0)`)
              .call(d3.axisLeft(y).ticks(5).tickSize(0).tickPadding(6).tickFormat((v) => pct(Number(v), 0))),
            c,
          );
          styleAxis(
            svg
              .append("g")
              .attr("transform", `translate(0,${HEIGHT - MARGIN.bottom})`)
              .call(d3.axisBottom(x).tickSize(0).tickPadding(8).tickFormat((w) => `${w}d`)),
            c,
            true,
          );
          const px = (r: ConePoint) => x(r.window) ?? 0;
          const band = (lo: (r: ConePoint) => number, hi: (r: ConePoint) => number, opacity: number) =>
            svg
              .append("path")
              .datum(rows)
              .attr(
                "d",
                d3
                  .area<ConePoint>()
                  .x(px)
                  .y0((r) => y(lo(r)))
                  .y1((r) => y(hi(r))),
              )
              .attr("fill", c.series[0])
              .attr("fill-opacity", opacity);
          band((r) => r.min, (r) => r.max, 0.1);
          band((r) => r.p25, (r) => r.p75, 0.18);
          const line = (acc: (r: ConePoint) => number | null | undefined, color: string, w = 2) =>
            svg
              .append("path")
              .datum(rows.filter((r) => acc(r) != null))
              .attr(
                "d",
                d3
                  .line<ConePoint>()
                  .x(px)
                  .y((r) => y(acc(r) ?? 0)),
              )
              .attr("fill", "none")
              .attr("stroke", color)
              .attr("stroke-width", w)
              .attr("stroke-linejoin", "round");
          line((r) => r.median, c.ink2, 1);
          line((r) => r.current, c.series[0]);
          svg
            .append("g")
            .selectAll("circle")
            .data(rows.filter((r) => r.current != null))
            .join("circle")
            .attr("cx", px)
            .attr("cy", (r) => y(r.current ?? 0))
            .attr("r", 4)
            .attr("fill", c.series[0])
            .attr("stroke", c.surface)
            .attr("stroke-width", 2);
          if (fc.length) {
            svg
              .append("path")
              .datum(fc)
              .attr(
                "d",
                d3
                  .line<{ window: number; vol: number }>()
                  .x((f) => x(f.window) ?? 0)
                  .y((f) => y(f.vol)),
              )
              .attr("fill", "none")
              .attr("stroke", c.series[1])
              .attr("stroke-width", 2)
              .attr("stroke-dasharray", "5 4");
          }
          // per-window hit targets
          const bw = x.step();
          svg
            .append("g")
            .selectAll("rect")
            .data(rows)
            .join("rect")
            .attr("x", (r) => px(r) - bw / 2)
            .attr("width", bw)
            .attr("y", MARGIN.top)
            .attr("height", HEIGHT - MARGIN.top - MARGIN.bottom)
            .attr("fill", "transparent")
            .on("pointermove", (event: PointerEvent, r) => {
              const [mx, my] = d3.pointer(event, svg.node());
              const tip: TooltipRow[] = [
                { value: pct(r.current), label: "today", color: c.series[0] },
                { value: `${pct(r.p25)} to ${pct(r.p75)}`, label: "middle 50%" },
                { value: pct(r.median), label: "median", color: c.ink2 },
                { value: `${pct(r.min)} to ${pct(r.max)}`, label: "range" },
              ];
              const f = fcByWindow.get(r.window);
              if (f) tip.push({ value: pct(f.vol), label: `GARCH, next ${f.horizon} sessions`, color: c.series[1] });
              tooltip.show(mx, my, `${r.window}-session window`, tip);
            })
            .on("pointerleave", () => tooltip.hide());
        }}
      />
    </ChartFrame>
  );
}
