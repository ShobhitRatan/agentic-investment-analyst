import * as d3 from "d3";

import { date, num } from "../lib/format";
import { ChartFrame } from "./ChartFrame";
import { styleAxis } from "./axes";
import { D3Chart } from "./D3Chart";
import { hoverBus } from "./hover";
import { MARGIN_RIGHT_AXIS as MARGIN } from "./theme";

interface Props {
  dates: Date[];
  rsi: (number | null)[];
  macdHist: (number | null)[];
  pctB: (number | null)[];
  domain: [number, number]; // shared with the price chart
}

interface Panel {
  key: string;
  label: string;
  values: (number | null)[];
  fixed?: [number, number];
  refs: number[]; // reference lines (RSI 30/70, %B 0/1, MACD 0)
  bars?: boolean;
}

const PANEL_H = 70;
const GAP = 14;

/** RSI, MACD histogram and Bollinger %B as small multiples on the price chart's x axis. */
export function IndicatorPanel({ dates, rsi, macdHist, pctB, domain }: Props) {
  const panels: Panel[] = [
    { key: "rsi", label: "RSI (14)", values: rsi, fixed: [0, 100], refs: [30, 70] },
    { key: "macd", label: "MACD histogram", values: macdHist, refs: [0], bars: true },
    { key: "pctb", label: "Bollinger %B", values: pctB, refs: [0, 1] },
  ];
  const height = MARGIN.top + panels.length * (PANEL_H + GAP) + 8;
  const lastIdx = dates.length - 1;
  const summary = `Latest RSI ${num(rsi[lastIdx], 1)}, MACD histogram ${num(macdHist[lastIdx], 2)}, Bollinger %B ${num(pctB[lastIdx], 2)}.`;
  const table = {
    columns: ["Date", "RSI (14)", "MACD hist.", "%B"],
    rows: dates
      .map((d, i) => [date(d), num(rsi[i], 1), num(macdHist[i], 2), num(pctB[i], 2)])
      .slice(-120)
      .reverse(),
  };

  return (
    <ChartFrame title="Indicators" subtitle="Shares the price chart's dates; hover either to compare." summary={summary} table={table}>
      <D3Chart
        height={height}
        ariaLabel={summary}
        deps={[dates, rsi, macdHist, pctB, domain[0], domain[1]]}
        render={(svg, { width, c, tooltip }) => {
          if (dates.length < 2) return;
          const [i0, i1] = domain;
          const innerW = width - MARGIN.left - MARGIN.right;
          const x = d3
            .scaleLinear()
            .domain([i0 - 0.5, i1 + 0.5])
            .range([MARGIN.left, MARGIN.left + innerW]);
          const step = innerW / Math.max(1, i1 - i0 + 1);
          const scales: d3.ScaleLinear<number, number>[] = [];

          panels.forEach((p, k) => {
            const top = MARGIN.top + k * (PANEL_H + GAP);
            const vis = p.values.slice(i0, i1 + 1);
            const ext = p.fixed ?? (d3.extent([...vis.filter((v): v is number => v != null), ...p.refs]) as [number, number]);
            const y = d3.scaleLinear().domain(ext).nice().range([top + PANEL_H, top]);
            scales.push(y);
            const g = svg.append("g");
            g.append("text")
              .attr("x", MARGIN.left)
              .attr("y", top - 3)
              .attr("fill", c.ink2)
              .attr("font-size", 11)
              .text(p.label);
            g.selectAll("line.ref")
              .data(p.refs)
              .join("line")
              .attr("x1", MARGIN.left)
              .attr("x2", MARGIN.left + innerW)
              .attr("y1", (v) => y(v))
              .attr("y2", (v) => y(v))
              .attr("stroke", c.axis)
              .attr("stroke-width", 1);
            const axis = g
              .append("g")
              .attr("transform", `translate(${MARGIN.left + innerW},0)`)
              .call(d3.axisRight(y).tickValues(p.refs.length ? p.refs : y.ticks(2)).tickSize(0).tickPadding(6));
            styleAxis(axis, c);
            if (p.bars) {
              const w = Math.max(1, Math.min(24, step * 0.7));
              g.selectAll("rect")
                .data(vis)
                .join("rect")
                .attr("x", (_, j) => x(i0 + j) - w / 2)
                .attr("width", w)
                .attr("y", (v) => (v == null ? y(0) : Math.min(y(v), y(0))))
                .attr("height", (v) => (v == null ? 0 : Math.abs(y(v) - y(0))))
                .attr("fill", c.series[0]);
            } else {
              g.append("path")
                .datum(vis)
                .attr(
                  "d",
                  d3
                    .line<number | null>()
                    .defined((v) => v != null)
                    .x((_, j) => x(i0 + j))
                    .y((v) => y(v ?? 0)),
                )
                .attr("fill", "none")
                .attr("stroke", c.series[0])
                .attr("stroke-width", 2)
                .attr("stroke-linejoin", "round");
            }
          });

          const cross = svg.append("g").attr("pointer-events", "none");
          const drawCross = (i: number | null) => {
            cross.selectAll("*").remove();
            if (i === null || i < i0 || i > i1) return;
            cross
              .append("line")
              .attr("x1", x(i))
              .attr("x2", x(i))
              .attr("y1", MARGIN.top)
              .attr("y2", height - 8)
              .attr("stroke", c.ink2)
              .attr("stroke-width", 1);
          };
          drawCross(hoverBus.getState().index);
          const unsubscribe = hoverBus.subscribe((s) => drawCross(s.index));

          svg
            .append("rect")
            .attr("x", MARGIN.left)
            .attr("y", MARGIN.top)
            .attr("width", innerW)
            .attr("height", height - MARGIN.top)
            .attr("fill", "transparent")
            .on("pointermove", (event: PointerEvent) => {
              const [mx, my] = d3.pointer(event);
              const i = Math.max(i0, Math.min(i1, Math.round(x.invert(mx))));
              const d = dates[i];
              if (!d) return;
              hoverBus.getState().setIndex(i);
              tooltip.show(mx, my, date(d), [
                { value: num(rsi[i], 1), label: "RSI (14)" },
                { value: num(macdHist[i], 2), label: "MACD histogram" },
                { value: num(pctB[i], 2), label: "%B" },
              ]);
            })
            .on("pointerleave", () => {
              hoverBus.getState().setIndex(null);
              tooltip.hide();
            });
          return unsubscribe;
        }}
      />
    </ChartFrame>
  );
}
