import * as d3 from "d3";
import { useNavigate } from "react-router";

import { ChartFrame } from "./ChartFrame";
import { D3Chart } from "./D3Chart";

export type RankBar = {
  key: string;
  name: string;
  value: number;
  marker?: number;
  label: string;
  cells: string[]; // the table view, after the name; matches `columns`
  tooltip: { value: string; label: string }[];
};

function labelWidth(width: number): number {
  return Math.min(210, Math.round(width * 0.42));
}

function clip(name: string, width: number): string {
  const max = Math.max(8, Math.floor(width / 6.6));
  return name.length > max ? `${name.slice(0, max - 1).trimEnd()}…` : name;
}

function roundedBar(x0: number, x1: number, y: number, height: number): string {
  const radius = Math.min(4, Math.abs(x1 - x0), height / 2);
  const dir = x1 >= x0 ? 1 : -1;
  return `M${x0},${y}H${x1 - dir * radius}Q${x1},${y} ${x1},${y + radius}V${y + height - radius}Q${x1},${y + height} ${x1 - dir * radius},${y + height}H${x0}Z`;
}

function quarter(date: string): string {
  return `Q${Math.ceil(Number(date.slice(5, 7)) / 3)} ${date.slice(0, 4)}`;
}

export function RankBarsChart({
  title,
  subtitle,
  bars,
  valueLabel,
  markerLabel,
  columns,
}: {
  title: string;
  subtitle: string;
  bars: RankBar[];
  valueLabel: string;
  markerLabel?: string;
  columns: string[];
}) {
  const navigate = useNavigate();
  const height = bars.length * 28 + 8;
  const summary = `${title}. ${bars
    .slice(0, 5)
    .map((bar) => `${bar.name}: ${bar.label}`)
    .join("; ")}`;
  return (
    <ChartFrame
      title={title}
      subtitle={subtitle}
      summary={summary}
      legend={
        markerLabel
          ? [
              { label: valueLabel, color: "var(--series-1)", kind: "rect" },
              { label: markerLabel, color: "var(--ink)", kind: "line" },
            ]
          : undefined
      }
      table={{
        columns,
        rows: bars.map((bar) => [bar.name, ...bar.cells]),
      }}
    >
      <D3Chart
        height={height}
        ariaLabel={summary}
        deps={[bars, valueLabel, markerLabel]}
        render={(svg, { width, c, tooltip }) => {
          const left = labelWidth(width);
          const max = d3.max(bars, (bar) => Math.max(bar.value, bar.marker ?? 0)) || 1;
          const x = d3.scaleLinear().domain([0, max]).range([left, width - (markerLabel ? 64 : 48)]);
          bars.forEach((bar, index) => {
            const y = index * 28 + 14;
            svg
              .append("text")
              .attr("x", 0)
              .attr("y", y)
              .attr("dy", "0.35em")
              .attr("font-size", 12)
              .attr("fill", c.ink)
              .text(clip(bar.name, left - 8));
            svg.append("path").attr("d", roundedBar(left, x(bar.value), y - 8, 16)).attr("fill", c.series[0]);
            if (bar.marker != null) {
              svg
                .append("line")
                .attr("x1", x(bar.marker))
                .attr("x2", x(bar.marker))
                .attr("y1", y - 11)
                .attr("y2", y + 11)
                .attr("stroke", c.ink)
                .attr("stroke-width", 2);
            }
            svg
              .append("text")
              .attr("x", markerLabel ? width : x(bar.value) + 6)
              .attr("text-anchor", markerLabel ? "end" : "start")
              .attr("y", y)
              .attr("dy", "0.35em")
              .attr("font-size", 12)
              .attr("class", "tabular")
              .attr("fill", c.ink)
              .text(bar.label);
            const row = svg
              .append("rect")
              .attr("y", index * 28)
              .attr("width", width)
              .attr("height", 28)
              .attr("fill", "transparent")
              .on("pointermove", (event: PointerEvent) => {
                const [px, py] = d3.pointer(event, svg.node());
                tooltip.show(px, py, bar.name, bar.tooltip);
              })
              .on("pointerleave", () => tooltip.hide());
            if (opens(bar.key)) {
              row.style("cursor", "pointer").on("click", () => navigate(`/ticker/${encodeURIComponent(bar.key)}`));
            }
          });
          svg.append("line").attr("x1", left).attr("x2", left).attr("y1", 0).attr("y2", height).attr("stroke", c.axis);
        }}
      />
    </ChartFrame>
  );
}

/** Whether a bar stands for a stock, whose page it opens. */
function opens(key: string) {
  return /^[A-Z0-9.-]+$/.test(key);
}

export function FundMovesChart({
  moves,
  subtitle,
}: {
  moves: { symbol: string; name: string; bought: number; sold: number }[];
  subtitle: string;
}) {
  const navigate = useNavigate();
  const height = 22 + moves.length * 28;
  const summary = `Funds buying and selling. ${moves.map((row) => `${row.name}: ${row.bought} bought, ${row.sold} sold`).join("; ")}`;
  return (
    <ChartFrame
      title="What funds bought and sold"
      subtitle={subtitle}
      summary={summary}
      legend={[
        { label: "Funds selling", color: "var(--div-pos)", kind: "rect" },
        { label: "Funds buying", color: "var(--div-neg)", kind: "rect" },
      ]}
      table={{
        columns: ["Company", "Ticker", "Funds buying", "Funds selling"],
        rows: moves.map((row) => [row.name, row.symbol, row.bought, row.sold]),
      }}
    >
      <D3Chart
        height={height}
        ariaLabel={summary}
        deps={[moves]}
        render={(svg, { width, c, tooltip }) => {
          const left = labelWidth(width);
          const soldMax = d3.max(moves, (row) => row.sold) || 1;
          const boughtMax = d3.max(moves, (row) => row.bought) || 1;
          const x = d3.scaleLinear().domain([-soldMax, boughtMax]).range([left + 18, width - 28]);
          svg.append("text").attr("x", x(0) - 6).attr("y", 10).attr("text-anchor", "end").attr("font-size", 12).attr("fill", c.ink2).text("Selling");
          svg.append("text").attr("x", x(0) + 6).attr("y", 10).attr("font-size", 12).attr("fill", c.ink2).text("Buying");
          moves.forEach((row, index) => {
            const y = 22 + index * 28 + 14;
            svg.append("text").attr("x", 0).attr("y", y).attr("dy", "0.35em").attr("font-size", 12).attr("fill", c.ink).text(clip(row.name, left - 8));
            if (row.sold) svg.append("path").attr("d", roundedBar(x(0) - 1, x(-row.sold), y - 8, 16)).attr("fill", c.divPos);
            if (row.bought) svg.append("path").attr("d", roundedBar(x(0) + 1, x(row.bought), y - 8, 16)).attr("fill", c.divNeg);
            svg.append("text").attr("x", x(-row.sold) - 6).attr("y", y).attr("dy", "0.35em").attr("text-anchor", "end").attr("font-size", 12).attr("class", "tabular").attr("fill", c.ink).text(String(row.sold));
            svg.append("text").attr("x", x(row.bought) + 6).attr("y", y).attr("dy", "0.35em").attr("font-size", 12).attr("class", "tabular").attr("fill", c.ink).text(String(row.bought));
            svg
              .append("rect")
              .attr("y", 22 + index * 28)
              .attr("width", width)
              .attr("height", 28)
              .attr("fill", "transparent")
              .style("cursor", "pointer")
              .on("click", () => navigate(`/ticker/${encodeURIComponent(row.symbol)}`))
              .on("pointermove", (event: PointerEvent) => {
                const [px, py] = d3.pointer(event, svg.node());
                tooltip.show(px, py, `${row.name} (${row.symbol})`, [
                  { value: String(row.bought), label: "funds bought" },
                  { value: String(row.sold), label: "funds sold" },
                ]);
              })
              .on("pointerleave", () => tooltip.hide());
          });
          svg.append("line").attr("x1", x(0)).attr("x2", x(0)).attr("y1", 18).attr("y2", height).attr("stroke", c.axis);
        }}
      />
    </ChartFrame>
  );
}

export function FundHistoryChart({
  title,
  subtitle = "Reported value of the shares in each quarterly filing.",
  history,
  format,
  valueLabel = "reported shares",
}: {
  title: string;
  subtitle?: string;
  history: { report_date: string; value: number; positions: number }[];
  format: (value: number) => string;
  valueLabel?: string;
}) {
  const height = 180;
  const summary = `${title}. ${history.map((row) => `${quarter(row.report_date)}: ${format(row.value)}`).join("; ")}`;
  return (
    <ChartFrame
      title={title}
      subtitle={subtitle}
      summary={summary}
      table={{
        columns: ["Quarter ending", "Reported shares", "Positions"],
        rows: history.map((row) => [row.report_date, format(row.value), row.positions.toLocaleString("en-US")]),
      }}
    >
      <D3Chart
        height={height}
        ariaLabel={summary}
        deps={[history]}
        render={(svg, { width, c, tooltip }) => {
          const plotWidth = Math.min(width, 640);
          const x = d3.scaleBand().domain(history.map((row) => row.report_date)).range([0, plotWidth]).padding(0.35);
          const y = d3.scaleLinear().domain([0, d3.max(history, (row) => row.value) || 1]).range([height - 28, 22]);
          history.forEach((row) => {
            const cx = (x(row.report_date) ?? 0) + x.bandwidth() / 2;
            const top = y(row.value);
            svg
              .append("path")
              .attr(
                "d",
                `M${cx - x.bandwidth() / 2},${height - 28}V${top + 4}Q${cx - x.bandwidth() / 2},${top} ${cx - x.bandwidth() / 2 + 4},${top}H${cx + x.bandwidth() / 2 - 4}Q${cx + x.bandwidth() / 2},${top} ${cx + x.bandwidth() / 2},${top + 4}V${height - 28}Z`,
              )
              .attr("fill", c.series[0]);
            svg.append("text").attr("x", cx).attr("y", top - 6).attr("text-anchor", "middle").attr("font-size", 11).attr("class", "tabular").attr("fill", c.ink).text(format(row.value));
            svg.append("text").attr("x", cx).attr("y", height - 8).attr("text-anchor", "middle").attr("font-size", 11).attr("fill", c.ink2).text(quarter(row.report_date));
            svg
              .append("rect")
              .attr("x", x(row.report_date) ?? 0)
              .attr("width", x.bandwidth())
              .attr("height", height)
              .attr("fill", "transparent")
              .on("pointermove", (event: PointerEvent) => {
                const [px, py] = d3.pointer(event, svg.node());
                tooltip.show(px, py, `Quarter ending ${row.report_date}`, [
                  { value: format(row.value), label: valueLabel },
                  { value: row.positions.toLocaleString("en-US"), label: "positions" },
                ]);
              })
              .on("pointerleave", () => tooltip.hide());
          });
          svg.append("line").attr("x1", 0).attr("x2", plotWidth).attr("y1", height - 28).attr("y2", height - 28).attr("stroke", c.axis);
        }}
      />
    </ChartFrame>
  );
}
