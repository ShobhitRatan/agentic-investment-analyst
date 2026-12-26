import type { Svg } from "./D3Chart";
import type { ChartColors } from "./theme";

export const ROW = 28; // height of one horizontal bar's slot
export const BAR = 16;
const CHAR = 6.6; // average width of a character at 12px

/** Space for the names on the left: up to 40% of the chart, at most 210px. */
export const nameWidth = (width: number) => Math.min(210, Math.round(width * 0.4));

/** Bar from x0 to x1 with a 4px rounded data end and a square baseline. */
export function barPath(x0: number, x1: number, y: number, h: number): string {
  const r = Math.min(4, Math.abs(x1 - x0), h / 2);
  const s = x1 >= x0 ? 1 : -1;
  return `M${x0},${y}H${x1 - s * r}Q${x1},${y} ${x1},${y + r}V${y + h - r}Q${x1},${y + h} ${x1 - s * r},${y + h}H${x0}Z`;
}

/** Column from the baseline y0 up to y1. */
export function columnPath(x: number, w: number, y0: number, y1: number): string {
  const r = Math.min(4, y0 - y1, w / 2);
  return `M${x},${y0}V${y1 + r}Q${x},${y1} ${x + r},${y1}H${x + w - r}Q${x + w},${y1} ${x + w},${y1 + r}V${y0}Z`;
}

export function rowName(svg: Svg, name: string, width: number, y: number, c: ChartColors) {
  const fits = Math.floor((width - 8) / CHAR);
  svg
    .append("text")
    .attr("x", 0)
    .attr("y", y)
    .attr("dy", "0.35em")
    .attr("font-size", 12)
    .attr("fill", c.ink)
    .text(name.length > fits ? `${name.slice(0, fits - 1).trimEnd()}\u2026` : name);
}
