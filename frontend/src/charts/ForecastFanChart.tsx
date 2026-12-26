import * as d3 from "d3";
import { useState } from "react";

import type { GrowthBand } from "../api/types";
import { date, money, pct } from "../lib/format";
import { ChartFrame } from "./ChartFrame";
import { gridY, styleAxis } from "./axes";
import { D3Chart } from "./D3Chart";
import { MARGIN } from "./theme";

interface Props {
  history: { date: Date; close: number }[];
  growth: GrowthBand[];
  currencySymbol: string;
}

interface FanPoint {
  date: Date;
  p10: number;
  p50: number;
  p90: number;
  label: string;
  cagr?: number;
}

const HEIGHT = 260;
const LABELS = ["1M", "3M", "12M"] as const;
type Label = (typeof LABELS)[number];

/** Trading sessions -> calendar date (5 sessions per 7 days; good enough for a projection axis). */
function addSessions(d: Date, sessions: number): Date {
  return d3.timeDay.offset(d, Math.round((sessions * 7) / 5));
}

/** Recent closes plus the projected 10th-90th percentile price range for each horizon. */
export function ForecastFanChart({ history, growth, currencySymbol }: Props) {
  const [horizon, setHorizon] = useState<Label>("3M");
  const last = history[history.length - 1];
  const bands = [...growth].sort((a, b) => a.horizon_days - b.horizon_days);
  const maxDays = bands.find((b) => b.label === horizon)?.horizon_days ?? 63;
  const shown = bands.filter((b) => b.horizon_days <= maxDays);
  const fan: FanPoint[] = last
    ? [
        { date: last.date, p10: last.close, p50: last.close, p90: last.close, label: "today" },
        ...shown.map((b) => ({
          date: addSessions(last.date, b.horizon_days),
          p10: last.close * (1 + b.p10),
          p50: last.close * (1 + b.p50),
          p90: last.close * (1 + b.p90),
          label: b.label,
          cagr: b.cagr_p50,
        })),
      ]
    : [];
  const end = fan[fan.length - 1];
  const summary =
    last && end && end.label !== "today"
      ? `Over ${end.label}, the model's 10th to 90th percentile price range is ${money(end.p10, currencySymbol)} to ${money(end.p90, currencySymbol)}, median ${money(end.p50, currencySymbol)}.`
      : "No projection available.";
  const table = {
    columns: ["Horizon", "10th pct return", "Median return", "90th pct return", "Median CAGR", "Method"],
    rows: bands.map((b) => [b.label, pct(b.p10, 1, true), pct(b.p50, 1, true), pct(b.p90, 1, true), pct(b.cagr_p50, 1, true), b.method]),
  };
  // recent history: about twice the projected span, at least 3 months
  const recentSessions = Math.max(63, Math.min(history.length, maxDays * 2));
  const recent = history.slice(-recentSessions);

  return (
    <ChartFrame
      title="Projected range"
      subtitle="Price paths are uncertain: the band is the 10th-90th percentile, the line the median"
      summary={summary}
      table={table}
      legend={[
        { label: "Closing price", color: "var(--ink-2)" },
        { label: "Median projection", color: "var(--series-1)" },
        { label: "10th-90th percentile", color: "var(--series-1)", kind: "rect" },
      ]}
      actions={
        <div role="group" aria-label="Projection horizon" className="flex overflow-hidden rounded-md border border-[var(--border)] text-xs">
          {LABELS.map((l) => (
            <button
              key={l}
              type="button"
              aria-pressed={horizon === l}
              onClick={() => setHorizon(l)}
              className={`px-2 py-1 ${horizon === l ? "bg-[var(--series-1)] text-white" : ""}`}
            >
              {l}
            </button>
          ))}
        </div>
      }
    >
      <D3Chart
        height={HEIGHT}
        ariaLabel={summary}
        deps={[history, growth, horizon, currencySymbol]}
        render={(svg, { width, c, tooltip }) => {
          if (!last || fan.length < 2) return;
          const innerW = width - MARGIN.left - MARGIN.right;
          const first = recent[0];
          if (!first || !end) return;
          const x = d3
            .scaleTime()
            .domain([first.date, end.date])
            .range([MARGIN.left, MARGIN.left + innerW]);
          const values = [...recent.map((h) => h.close), ...fan.flatMap((f) => [f.p10, f.p90])];
          const y = d3
            .scaleLinear()
            .domain(d3.extent(values) as [number, number])
            .nice()
            .range([HEIGHT - MARGIN.bottom, MARGIN.top]);
          gridY(svg.append("g"), y, MARGIN.left, MARGIN.left + innerW, c);
          styleAxis(
            svg
              .append("g")
              .attr("transform", `translate(${MARGIN.left},0)`)
              .call(d3.axisLeft(y).ticks(5).tickSize(0).tickPadding(6).tickFormat((v) => money(Number(v), currencySymbol, 0))),
            c,
          );
          styleAxis(
            svg
              .append("g")
              .attr("transform", `translate(0,${HEIGHT - MARGIN.bottom})`)
              .call(d3.axisBottom(x).ticks(Math.max(2, Math.floor(innerW / 110))).tickSize(0).tickPadding(8)),
            c,
            true,
          );
          // "today" divider
          svg
            .append("line")
            .attr("x1", x(last.date))
            .attr("x2", x(last.date))
            .attr("y1", MARGIN.top)
            .attr("y2", HEIGHT - MARGIN.bottom)
            .attr("stroke", c.axis);
          svg
            .append("path")
            .datum(fan)
            .attr(
              "d",
              d3
                .area<FanPoint>()
                .x((f) => x(f.date))
                .y0((f) => y(f.p10))
                .y1((f) => y(f.p90))
                .curve(d3.curveMonotoneX),
            )
            .attr("fill", c.series[0])
            .attr("fill-opacity", 0.15);
          svg
            .append("path")
            .datum(recent)
            .attr(
              "d",
              d3
                .line<{ date: Date; close: number }>()
                .x((h) => x(h.date))
                .y((h) => y(h.close)),
            )
            .attr("fill", "none")
            .attr("stroke", c.ink2)
            .attr("stroke-width", 2)
            .attr("stroke-linejoin", "round");
          svg
            .append("path")
            .datum(fan)
            .attr(
              "d",
              d3
                .line<FanPoint>()
                .x((f) => x(f.date))
                .y((f) => y(f.p50))
                .curve(d3.curveMonotoneX),
            )
            .attr("fill", "none")
            .attr("stroke", c.series[0])
            .attr("stroke-width", 2);
          const points = fan.slice(1);
          svg
            .append("g")
            .selectAll("circle")
            .data(points)
            .join("circle")
            .attr("cx", (f) => x(f.date))
            .attr("cy", (f) => y(f.p50))
            .attr("r", 4)
            .attr("fill", c.series[0])
            .attr("stroke", c.surface)
            .attr("stroke-width", 2);
          // direct label: projected CAGR at the end point only
          if (end.cagr != null) {
            svg
              .append("text")
              .attr("x", x(end.date) - 6)
              .attr("y", y(end.p50) - 10)
              .attr("text-anchor", "end")
              .attr("font-size", 11)
              .attr("fill", c.ink)
              .attr("stroke", c.surface) // halo, so the label stays readable over the price line
              .attr("stroke-width", 4)
              .attr("paint-order", "stroke")
              .text(`${end.label} median ${pct(end.cagr, 1, true)}/yr`);
          }
          svg
            .append("g")
            .selectAll("circle")
            .data(points)
            .join("circle")
            .attr("cx", (f) => x(f.date))
            .attr("cy", (f) => y(f.p50))
            .attr("r", 14)
            .attr("fill", "transparent")
            .on("pointermove", (event: PointerEvent, f) => {
              const [mx, my] = d3.pointer(event, svg.node());
              tooltip.show(mx, my, `${f.label} (${date(f.date)})`, [
                { value: money(f.p90, currencySymbol), label: "90th percentile" },
                { value: money(f.p50, currencySymbol), label: "median", color: c.series[0] },
                { value: money(f.p10, currencySymbol), label: "10th percentile" },
              ]);
            })
            .on("pointerleave", () => tooltip.hide());
        }}
      />
    </ChartFrame>
  );
}
