import * as d3 from "d3";

import { date, num, pct } from "../lib/format";
import { ChartFrame } from "./ChartFrame";
import { gridY, styleAxis } from "./axes";
import { D3Chart, type TooltipRow } from "./D3Chart";
import { MARGIN } from "./theme";

export interface EquitySeries {
  key: string;
  label: string;
  equity: (number | null)[];
  drawdown: (number | null)[];
}

interface Props {
  dates: Date[];
  series: EquitySeries[]; // fixed order: strategy, buy-and-hold, benchmark (color follows the entity)
}

const EQ_H = 220;
const GAP = 28;
const DD_H = 110;
const HEIGHT = MARGIN.top + EQ_H + GAP + DD_H + MARGIN.bottom;

/** Two panels sharing x: growth of 1 on a log scale, and the underwater (drawdown) chart. */
export function EquityCurveChart({ dates, series }: Props) {
  const lastI = dates.length - 1;
  const summary = series
    .map((s) => `${s.label}: final ${num(s.equity[lastI], 2)}x, worst drawdown ${pct(d3.min(s.drawdown.filter((v): v is number => v != null)))}`)
    .join(". ");
  const table = {
    columns: ["Date", ...series.flatMap((s) => [`${s.label} equity`, `${s.label} drawdown`])],
    rows: dates
      .map((d, i) => [date(d), ...series.flatMap((s) => [num(s.equity[i], 3), pct(s.drawdown[i])])])
      .filter((_, i) => i % 5 === 0 || i === lastI)
      .reverse(),
  };
  return (
    <ChartFrame
      title="Equity curve and drawdown"
      subtitle="Growth of 1 unit, after trading costs (log scale); below, the decline from each series' previous peak"
      summary={summary}
      table={table}
      legend={series.map((s, k) => ({ label: s.label, color: `var(--series-${k + 1})` }))}
    >
      <D3Chart
        height={HEIGHT}
        ariaLabel={summary}
        deps={[dates, series]}
        render={(svg, { width, c, tooltip }) => {
          if (dates.length < 2) return;
          const innerW = width - MARGIN.left - MARGIN.right;
          const x = d3
            .scaleTime()
            .domain(d3.extent(dates) as [Date, Date])
            .range([MARGIN.left, MARGIN.left + innerW]);
          const eqVals = series.flatMap((s) => s.equity.filter((v): v is number => v != null && v > 0));
          const [lo = 1, hi = 1] = d3.extent(eqVals);
          const y = d3
            .scaleLog()
            .domain([lo * 0.97, hi * 1.03])
            .range([MARGIN.top + EQ_H, MARGIN.top]);
          // round values at least 18px apart, so labels never overlap on the log scale
          const yTicks: number[] = [];
          for (const v of hi / lo < 10 ? d3.ticks(lo, hi, 6) : y.ticks()) {
            const below = yTicks[yTicks.length - 1];
            if (v > 0 && (below === undefined || y(below) - y(v) >= 18)) yTicks.push(v);
          }
          const ddTop = MARGIN.top + EQ_H + GAP;
          const ddMin = d3.min(series.flatMap((s) => s.drawdown.filter((v): v is number => v != null))) ?? -0.1;
          const yd = d3
            .scaleLinear()
            .domain([Math.min(ddMin, -0.01), 0])
            .nice()
            .range([ddTop + DD_H, ddTop]);

          gridY(svg.append("g"), y, MARGIN.left, MARGIN.left + innerW, c, 4, yTicks);
          gridY(svg.append("g"), yd, MARGIN.left, MARGIN.left + innerW, c, 3);
          styleAxis(
            svg
              .append("g")
              .attr("transform", `translate(${MARGIN.left},0)`)
              .call(d3.axisLeft(y).tickValues(yTicks).tickSize(0).tickPadding(6).tickFormat((v) => `${num(Number(v), 2)}x`)),
            c,
          );
          styleAxis(
            svg
              .append("g")
              .attr("transform", `translate(${MARGIN.left},0)`)
              .call(d3.axisLeft(yd).ticks(3).tickSize(0).tickPadding(6).tickFormat((v) => pct(Number(v), 0))),
            c,
          );
          styleAxis(
            svg
              .append("g")
              .attr("transform", `translate(0,${ddTop + DD_H})`)
              .call(d3.axisBottom(x).ticks(Math.max(2, Math.floor(innerW / 110))).tickSize(0).tickPadding(8)),
            c,
            true,
          );
          svg
            .append("text")
            .attr("x", MARGIN.left)
            .attr("y", ddTop - 6)
            .attr("font-size", 11)
            .attr("fill", c.ink2)
            .text("Drawdown");
          // zero baseline of the drawdown panel
          svg
            .append("line")
            .attr("x1", MARGIN.left)
            .attr("x2", MARGIN.left + innerW)
            .attr("y1", yd(0))
            .attr("y2", yd(0))
            .attr("stroke", c.axis);

          series.forEach((s, k) => {
            const color = c.series[k] ?? c.ink2;
            svg
              .append("path")
              .datum(s.equity)
              .attr(
                "d",
                d3
                  .line<number | null>()
                  .defined((v) => v != null && v > 0)
                  .x((_, i) => x(dates[i] ?? 0))
                  .y((v) => y(v ?? 1)),
              )
              .attr("fill", "none")
              .attr("stroke", color)
              .attr("stroke-width", 2)
              .attr("stroke-linejoin", "round");
            if (k === 0) {
              svg
                .append("path")
                .datum(s.drawdown)
                .attr(
                  "d",
                  d3
                    .area<number | null>()
                    .defined((v) => v != null)
                    .x((_, i) => x(dates[i] ?? 0))
                    .y0(yd(0))
                    .y1((v) => yd(v ?? 0)),
                )
                .attr("fill", color)
                .attr("fill-opacity", 0.1);
            }
            svg
              .append("path")
              .datum(s.drawdown)
              .attr(
                "d",
                d3
                  .line<number | null>()
                  .defined((v) => v != null)
                  .x((_, i) => x(dates[i] ?? 0))
                  .y((v) => yd(v ?? 0)),
              )
              .attr("fill", "none")
              .attr("stroke", color)
              .attr("stroke-width", k === 0 ? 2 : 1);
          });

          // crosshair + one tooltip listing every series
          const cross = svg.append("line").attr("stroke", c.ink2).attr("y1", MARGIN.top).attr("y2", ddTop + DD_H).attr("visibility", "hidden");
          const bisect = d3.bisector((d: Date) => d).center;
          svg
            .append("rect")
            .attr("x", MARGIN.left)
            .attr("y", MARGIN.top)
            .attr("width", innerW)
            .attr("height", ddTop + DD_H - MARGIN.top)
            .attr("fill", "transparent")
            .on("pointermove", (event: PointerEvent) => {
              const [mx, my] = d3.pointer(event);
              const i = bisect(dates, x.invert(mx));
              const d = dates[i];
              if (!d) return;
              cross.attr("x1", x(d)).attr("x2", x(d)).attr("visibility", "visible");
              const rows: TooltipRow[] = series.map((s, k) => ({
                value: `${num(s.equity[i], 3)}x (${pct(s.drawdown[i])})`,
                label: s.label,
                color: c.series[k],
              }));
              tooltip.show(mx, my, date(d), rows);
            })
            .on("pointerleave", () => {
              cross.attr("visibility", "hidden");
              tooltip.hide();
            });
        }}
      />
    </ChartFrame>
  );
}
