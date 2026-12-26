import * as d3 from "d3";

import { clusterOrder } from "../lib/cluster";
import { num } from "../lib/format";
import { ChartFrame } from "./ChartFrame";
import { D3Chart } from "./D3Chart";

interface Props {
  matrix: Record<string, Record<string, number>>;
}


/** Diverging blue (negative) - gray (0) - red (positive) correlation of daily returns. */
export function CorrelationHeatmap({ matrix }: Props) {
  const symbols = clusterOrder(matrix);
  const cell = 44;
  const top = 8;
  const height = top + symbols.length * cell + 72;
  const summary = `Correlation of daily returns over the past year between ${symbols.join(", ")}.`;
  const table = {
    columns: ["", ...symbols],
    rows: symbols.map((a) => [a, ...symbols.map((b) => num(matrix[a]?.[b], 2))]),
  };
  return (
    <ChartFrame
      title="Correlation"
      subtitle="Daily returns, past year. Red = move together (less diversification); blue = move apart."
      summary={summary}
      table={table}
    >
      <D3Chart
        height={height}
        ariaLabel={summary}
        deps={[matrix]}
        render={(svg, { width, c, tooltip }) => {
          const color = d3.scaleDiverging<string>().domain([-1, 0, 1]).interpolator(d3.piecewise(d3.interpolateLab, [c.divNeg, c.divMid, c.divPos]));
          const textOn = (v: number) => (Math.abs(v) > 0.55 ? "#ffffff" : c.ink);
          const longest = Math.max(4, ...symbols.map((symbol) => symbol.length));
          const left = Math.min(96, Math.max(56, longest * 6.4 + 10));
          const fitted = symbols.length ? (width - left - 4) / symbols.length : cell;
          const size = Math.max(22, Math.min(cell, fitted));
          const g = svg.append("g");
          symbols.forEach((a, i) => {
            g.append("text")
              .attr("x", left - 6)
              .attr("y", top + i * size + size / 2 + 4)
              .attr("text-anchor", "end")
              .attr("font-size", size < 32 ? 9 : 11)
              .attr("fill", c.ink2)
              .text(a);
            symbols.forEach((b, j) => {
              const v = matrix[a]?.[b] ?? 0;
              const x0 = left + j * size;
              const y0 = top + i * size;
              g.append("rect")
                .attr("x", x0 + 1)
                .attr("y", y0 + 1)
                .attr("width", Math.max(1, size - 2))
                .attr("height", Math.max(1, size - 2))
                .attr("rx", 4)
                .attr("fill", color(v))
                .on("pointermove", (event: PointerEvent) => {
                  const [mx, my] = d3.pointer(event, svg.node());
                  tooltip.show(mx, my, `${a} vs ${b}`, [{ value: num(v, 2), label: "correlation" }]);
                })
                .on("pointerleave", () => tooltip.hide());
              if (size >= 32) {
                g.append("text")
                  .attr("x", x0 + size / 2)
                  .attr("y", y0 + size / 2 + 4)
                  .attr("text-anchor", "middle")
                  .attr("font-size", size < 40 ? 9 : 11)
                  .attr("pointer-events", "none")
                  .attr("fill", textOn(v))
                  .attr("class", "tabular")
                  .text(num(v, 2));
              }
            });
            g.append("text")
              .attr("transform", `translate(${left + i * size + size / 2},${top + symbols.length * size + 8}) rotate(40)`)
              .attr("font-size", size < 32 ? 9 : 11)
              .attr("fill", c.ink2)
              .text(a);
          });
        }}
      />
    </ChartFrame>
  );
}
