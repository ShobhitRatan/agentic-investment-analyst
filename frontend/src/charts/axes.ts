import * as d3 from "d3";

import type { ChartColors } from "./theme";

/** Recessive axis styling: hairline, secondary ink, no domain line unless it is the baseline. */
export function styleAxis(g: d3.Selection<SVGGElement, unknown, null, undefined>, c: ChartColors, keepDomain = false) {
  g.selectAll("text").attr("fill", c.ink2).attr("font-size", 11).attr("class", "tabular");
  g.selectAll("line").attr("stroke", c.axis);
  g.select(".domain").attr("stroke", keepDomain ? c.axis : "none");
}

export function gridY(
  g: d3.Selection<SVGGElement, unknown, null, undefined>,
  y: d3.ScaleLinear<number, number> | d3.ScaleLogarithmic<number, number>,
  x0: number,
  x1: number,
  c: ChartColors,
  ticks = 5,
  values = y.ticks(ticks),
) {
  g.selectAll("line.grid")
    .data(values)
    .join("line")
    .attr("class", "grid")
    .attr("x1", x0)
    .attr("x2", x1)
    .attr("y1", (d) => y(d))
    .attr("y2", (d) => y(d))
    .attr("stroke", c.grid)
    .attr("stroke-width", 1);
}
