import * as d3 from "d3";

import type { StockMove } from "../api/types";
import { BAR, barPath, nameWidth, ROW, rowName } from "./bars";
import { ChartFrame } from "./ChartFrame";
import { D3Chart } from "./D3Chart";

const TOP = 18;

/** For each stock, how many funds sold (left) and how many bought (right) in the newest quarter. */
export function FundMoves({ moves, subtitle, onSelect }: { moves: StockMove[]; subtitle: string; onSelect?: (symbol: string) => void }) {
  const summary = `Funds buying and selling. ${moves.map((m) => `${m.name}: ${m.bought} bought, ${m.sold} sold`).join("; ")}`;
  const height = TOP + moves.length * ROW + 4;
  return (
    <ChartFrame
      title="What funds bought and sold"
      subtitle={subtitle}
      summary={summary}
      table={{
        columns: ["Company", "Ticker", "Funds buying", "Funds selling"],
        rows: moves.map((m) => [m.name, m.symbol, m.bought, m.sold]),
      }}
      legend={[
        { label: "Funds selling", color: "var(--div-pos)", kind: "rect" },
        { label: "Funds buying", color: "var(--div-neg)", kind: "rect" },
      ]}
    >
      <D3Chart
        height={height}
        ariaLabel={summary}
        deps={[moves]}
        render={(svg, { width, c, tooltip }) => {
          const left = nameWidth(width);
          const sold = d3.max(moves, (m) => m.sold) || 1;
          const bought = d3.max(moves, (m) => m.bought) || 1;
          const x = d3
            .scaleLinear()
            .domain([-sold, bought])
            .range([left + 22, width - 24]);
          const text = (label: string, tx: number, ty: number, anchor: string, color: string) =>
            svg
              .append("text")
              .attr("x", tx)
              .attr("y", ty)
              .attr("dy", "0.35em")
              .attr("text-anchor", anchor)
              .attr("font-size", 12)
              .attr("class", "tabular")
              .attr("fill", color)
              .text(label);
          text("Selling", x(0) - 6, 7, "end", c.ink2);
          text("Buying", x(0) + 6, 7, "start", c.ink2);
          moves.forEach((m, i) => {
            const y = TOP + i * ROW + ROW / 2;
            rowName(svg, m.name, left, y, c);
            const g = svg.append("g");
            if (m.sold) g.append("path").attr("d", barPath(x(0) - 1, x(-m.sold), y - BAR / 2, BAR)).attr("fill", c.divPos);
            if (m.bought) g.append("path").attr("d", barPath(x(0) + 1, x(m.bought), y - BAR / 2, BAR)).attr("fill", c.divNeg);
            text(String(m.sold), x(-m.sold) - 6, y, "end", c.ink);
            text(String(m.bought), x(m.bought) + 6, y, "start", c.ink);
            svg
              .append("rect")
              .attr("y", TOP + i * ROW)
              .attr("width", width)
              .attr("height", ROW)
              .attr("fill", "transparent")
              .style("cursor", onSelect ? "pointer" : "default")
              .on("click", () => onSelect?.(m.symbol))
              .on("pointermove", (event: PointerEvent) => {
                g.attr("opacity", 0.8);
                const [mx, my] = d3.pointer(event, svg.node());
                tooltip.show(mx, my, `${m.name} (${m.symbol})`, [
                  { value: String(m.bought), label: "funds bought", color: c.divNeg },
                  { value: String(m.sold), label: "funds sold", color: c.divPos },
                ]);
              })
              .on("pointerleave", () => {
                g.attr("opacity", 1);
                tooltip.hide();
              });
          });
          svg.append("line").attr("x1", x(0)).attr("x2", x(0)).attr("y1", TOP).attr("y2", height).attr("stroke", c.axis);
        }}
      />
    </ChartFrame>
  );
}
