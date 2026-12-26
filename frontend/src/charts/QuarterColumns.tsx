import * as d3 from "d3";

import { date } from "../lib/format";
import { columnPath } from "./bars";
import { ChartFrame } from "./ChartFrame";
import { D3Chart } from "./D3Chart";

export interface QuarterValue {
  date: string; // last day of the quarter
  value: number;
  extra?: { label: string; value: string };
}

interface Props {
  title: string;
  subtitle: string;
  valueLabel: string;
  quarters: QuarterValue[];
  format: (v: number) => string;
  height?: number;
}

const BOTTOM = 22;
const TOP = 20;
const MAX_BAR = 24;

const quarter = (iso: string) => `Q${Math.ceil(Number(iso.slice(5, 7)) / 3)} ${iso.slice(0, 4)}`;

/** One column per quarter, with the value on top. */
export function QuarterColumns({ title, subtitle, valueLabel, quarters, format, height = 180 }: Props) {
  const summary = `${title}. ${quarters.map((q) => `${quarter(q.date)}: ${format(q.value)}`).join("; ")}`;
  const extra = quarters[0]?.extra;
  return (
    <ChartFrame
      title={title}
      subtitle={subtitle}
      summary={summary}
      table={{
        columns: ["Quarter ending", valueLabel, ...(extra ? [extra.label] : [])],
        rows: quarters.map((q) => [date(q.date), format(q.value), ...(q.extra ? [q.extra.value] : [])]),
      }}
    >
      <D3Chart
        height={height}
        ariaLabel={summary}
        deps={[quarters]}
        render={(svg, { width, c, tooltip }) => {
          const base = height - BOTTOM;
          const x = d3
            .scaleBand()
            .domain(quarters.map((q) => q.date))
            .range([0, Math.min(width, 640)]);
          const y = d3
            .scaleLinear()
            .domain([0, d3.max(quarters, (q) => q.value) || 1])
            .range([base, TOP]);
          const w = Math.min(MAX_BAR, x.bandwidth() * 0.6);
          for (const q of quarters) {
            const mid = (x(q.date) ?? 0) + x.bandwidth() / 2;
            const bar = svg.append("path").attr("fill", c.series[0]);
            if (q.value > 0) bar.attr("d", columnPath(mid - w / 2, w, base, y(q.value)));
            const label = (text: string, ty: number, color: string) =>
              svg
                .append("text")
                .attr("x", mid)
                .attr("y", ty)
                .attr("text-anchor", "middle")
                .attr("font-size", 12)
                .attr("class", "tabular")
                .attr("fill", color)
                .text(text);
            label(format(q.value), y(q.value) - 6, c.ink);
            label(quarter(q.date), height - 5, c.ink2);
            svg
              .append("rect")
              .attr("x", x(q.date) ?? 0)
              .attr("width", x.bandwidth())
              .attr("height", height)
              .attr("fill", "transparent")
              .on("pointermove", (event: PointerEvent) => {
                bar.attr("opacity", 0.8);
                const [mx, my] = d3.pointer(event, svg.node());
                tooltip.show(mx, my, `Quarter ending ${date(q.date)}`, [
                  { value: format(q.value), label: valueLabel.toLowerCase() },
                  ...(q.extra ? [{ value: q.extra.value, label: q.extra.label.toLowerCase() }] : []),
                ]);
              })
              .on("pointerleave", () => {
                bar.attr("opacity", 1);
                tooltip.hide();
              });
          }
          svg.append("line").attr("x1", 0).attr("x2", Math.min(width, 640)).attr("y1", base).attr("y2", base).attr("stroke", c.axis);
        }}
      />
    </ChartFrame>
  );
}
