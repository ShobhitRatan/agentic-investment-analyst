import * as d3 from "d3";

import { BAR, barPath, nameWidth, ROW, rowName } from "./bars";
import { ChartFrame, type TableData } from "./ChartFrame";
import { D3Chart, type TooltipRow } from "./D3Chart";

export interface RankedBar {
  key: string;
  name: string;
  value: number;
  /** Drawn as a line across the bar, e.g. the quarter before. */
  marker?: number | null;
  tooltip: TooltipRow[];
}

interface Props {
  title: string;
  subtitle: string;
  bars: RankedBar[];
  format: (v: number) => string;
  table: TableData;
  valueLabel: string;
  markerLabel?: string;
  onSelect?: (key: string) => void;
}

/** Horizontal bars, largest first, with the value at the tip. */
export function RankedBars({ title, subtitle, bars, format, table, valueLabel, markerLabel, onSelect }: Props) {
  const summary = `${title}. ${bars.slice(0, 5).map((b) => `${b.name}: ${format(b.value)}`).join("; ")}`;
  const height = bars.length * ROW + 4;
  return (
    <ChartFrame
      title={title}
      subtitle={subtitle}
      summary={summary}
      table={table}
      legend={
        markerLabel
          ? [
              { label: valueLabel, color: "var(--series-1)", kind: "rect" },
              { label: markerLabel, color: "var(--ink)", kind: "line" },
            ]
          : undefined
      }
    >
      <D3Chart
        height={height}
        ariaLabel={summary}
        deps={[bars]}
        render={(svg, { width, c, tooltip }) => {
          const left = nameWidth(width);
          const max = d3.max(bars, (b) => Math.max(b.value, b.marker ?? 0)) || 1;
          const x = d3.scaleLinear().domain([0, max]).range([left, width - (markerLabel ? 52 : 36)]);
          bars.forEach((b, i) => {
            const y = i * ROW + ROW / 2;
            rowName(svg, b.name, left, y, c);
            const bar = svg.append("path").attr("d", barPath(left, x(b.value), y - BAR / 2, BAR)).attr("fill", c.series[0]);
            if (b.marker != null) {
              svg
                .append("line")
                .attr("x1", x(b.marker))
                .attr("x2", x(b.marker))
                .attr("y1", y - BAR / 2 - 3)
                .attr("y2", y + BAR / 2 + 3)
                .attr("stroke", c.ink)
                .attr("stroke-width", 2);
            }
            svg
              .append("text")
              .attr("x", markerLabel ? width : x(b.value) + 6) // beside a marker, the number would seem to be the marker's
              .attr("text-anchor", markerLabel ? "end" : "start")
              .attr("y", y)
              .attr("dy", "0.35em")
              .attr("font-size", 12)
              .attr("class", "tabular")
              .attr("fill", c.ink)
              .text(format(b.value));
            svg
              .append("rect") // the whole row reacts, not just the bar
              .attr("y", i * ROW)
              .attr("width", width)
              .attr("height", ROW)
              .attr("fill", "transparent")
              .style("cursor", onSelect ? "pointer" : "default")
              .on("click", () => onSelect?.(b.key))
              .on("pointermove", (event: PointerEvent) => {
                bar.attr("opacity", 0.8);
                const [mx, my] = d3.pointer(event, svg.node());
                tooltip.show(mx, my, b.name, b.tooltip);
              })
              .on("pointerleave", () => {
                bar.attr("opacity", 1);
                tooltip.hide();
              });
          });
          svg.append("line").attr("x1", left).attr("x2", left).attr("y1", 0).attr("y2", height).attr("stroke", c.axis);
        }}
      />
    </ChartFrame>
  );
}
