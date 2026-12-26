import * as d3 from "d3";

import type { VolOutlook } from "../api/types";
import { pct } from "../lib/format";
import { styleAxis } from "./axes";
import { ChartFrame } from "./ChartFrame";
import { D3Chart } from "./D3Chart";
import { MARGIN } from "./theme";

const HEIGHT = 200;

/**
 * The one forecast with real out-of-sample skill: will volatility rise over the next month?
 * Shows the prediction and, as its confidence, how often the model was right at that confidence
 * level in walk-forward testing (never a made-up confidence).
 */
export function VolOutlookCard({ outlook }: { outlook: VolOutlook }) {
  const rises = outlook.direction === "rise";
  const p = rises ? outlook.p_rise : 1 - outlook.p_rise;
  const bins = outlook.reliability ?? [];
  const inBin = (lo: number, hi: number) => outlook.confidence >= lo && (outlook.confidence < hi || hi >= 1);
  const headline = `${pct(p, 0)} chance volatility ${rises ? "rises" : "eases"} over the next ${outlook.horizon_days} sessions`;
  const track =
    outlook.historical_accuracy != null
      ? `When this confident, the model was right ${pct(outlook.historical_accuracy, 0)} of the time (${outlook.historical_cases.toLocaleString("en-US")} past out-of-sample cases).`
      : "Too few past cases at this confidence level to quote a track record.";
  const summary = `${headline}. ${track}`;
  const label = (lo: number, hi: number) => `${Math.round(lo * 100)}-${Math.round(Math.min(hi, 1) * 100)}%`;

  return (
    <ChartFrame
      title="Volatility outlook"
      subtitle="Will realized volatility over the next month be above today's 20-day volatility?"
      summary={summary}
      table={{
        columns: ["Model confidence", "Past cases", "Accuracy (out of sample)"],
        rows: bins.map((b) => [label(b.confidence_lo, b.confidence_hi), b.n.toLocaleString("en-US"), pct(b.accuracy, 1)]),
      }}
    >
      <p className="text-base font-semibold">{headline}</p>
      <p className="muted mt-1 text-sm">{track}</p>
      <dl className="tabular mt-3 grid grid-cols-3 gap-2 text-xs">
        <div>
          <dt className="muted">Overall accuracy</dt>
          <dd className="text-sm font-semibold">{pct(outlook.oos_accuracy, 0)}</dd>
          <dd className="muted">naive rule {pct(outlook.oos_naive_accuracy, 0)}</dd>
        </div>
        <div>
          <dt className="muted">Most confident 20%</dt>
          <dd className="text-sm font-semibold">{pct(outlook.oos_top20_accuracy, 0)}</dd>
          <dd className="muted">accuracy</dd>
        </div>
        <div>
          <dt className="muted">AUC</dt>
          <dd className="text-sm font-semibold">{outlook.oos_auc.toFixed(2)}</dd>
          <dd className="muted">0.5 = coin flip</dd>
        </div>
      </dl>
      {bins.length > 0 && (
        <>
          <p className="muted mt-3 text-xs">Accuracy by model confidence (walk-forward, out of sample). Highlighted: today's level.</p>
          <D3Chart
            height={HEIGHT}
            ariaLabel={`Out-of-sample accuracy by confidence: ${bins.map((b) => `${label(b.confidence_lo, b.confidence_hi)} ${pct(b.accuracy, 0)}`).join(", ")}`}
            deps={[outlook]}
            render={(svg, { width, c, tooltip }) => {
              const innerW = width - MARGIN.left - MARGIN.right;
              const x = d3
                .scaleBand<string>()
                .domain(bins.map((b) => label(b.confidence_lo, b.confidence_hi)))
                .range([MARGIN.left, MARGIN.left + innerW])
                .padding(0.35);
              const y = d3.scaleLinear().domain([0, 1]).range([HEIGHT - MARGIN.bottom, MARGIN.top]);
              styleAxis(
                svg
                  .append("g")
                  .attr("transform", `translate(${MARGIN.left},0)`)
                  .call(d3.axisLeft(y).tickValues([0, 0.5, 1]).tickSize(0).tickPadding(6).tickFormat((v) => pct(Number(v), 0))),
                c,
              );
              styleAxis(
                svg
                  .append("g")
                  .attr("transform", `translate(0,${HEIGHT - MARGIN.bottom})`)
                  .call(d3.axisBottom(x).tickSize(0).tickPadding(6).tickFormat((d) => (x.step() < 52 ? d.replace("%", "") : d))),
                c,
                true,
              );
              // coin-flip reference
              svg
                .append("line")
                .attr("x1", MARGIN.left)
                .attr("x2", MARGIN.left + innerW)
                .attr("y1", y(0.5))
                .attr("y2", y(0.5))
                .attr("stroke", c.axis);
              const bw = Math.min(24, x.bandwidth());
              const g = svg
                .append("g")
                .selectAll("g")
                .data(bins)
                .join("g")
                .attr("transform", (b) => `translate(${(x(label(b.confidence_lo, b.confidence_hi)) ?? 0) + x.bandwidth() / 2},0)`);
              // bar with a 4px rounded data end, square at the baseline
              g.append("path")
                .attr("d", (b) => {
                  const top = y(b.accuracy);
                  const base = y(0);
                  const r = Math.min(4, (base - top) / 2);
                  const l = -bw / 2;
                  const rt = bw / 2;
                  return `M${l},${base}V${top + r}Q${l},${top} ${l + r},${top}H${rt - r}Q${rt},${top} ${rt},${top + r}V${base}Z`;
                })
                .attr("fill", c.series[0])
                .attr("fill-opacity", (b) => (inBin(b.confidence_lo, b.confidence_hi) ? 1 : 0.35));
              g.append("text")
                .attr("y", (b) => y(b.accuracy) - 6)
                .attr("text-anchor", "middle")
                .attr("font-size", 11)
                .attr("fill", c.ink)
                .attr("class", "tabular")
                .text((b) => pct(b.accuracy, 0));
              g.append("rect") // hit target larger than the bar
                .attr("x", -x.bandwidth() / 2)
                .attr("width", x.bandwidth())
                .attr("y", MARGIN.top)
                .attr("height", HEIGHT - MARGIN.top - MARGIN.bottom)
                .attr("fill", "transparent")
                .on("pointermove", (event: PointerEvent, b) => {
                  const [mx, my] = d3.pointer(event, svg.node());
                  tooltip.show(mx, my, `Confidence ${label(b.confidence_lo, b.confidence_hi)}`, [
                    { value: pct(b.accuracy, 1), label: "right (out of sample)" },
                    { value: b.n.toLocaleString("en-US"), label: "past cases" },
                  ]);
                })
                .on("pointerleave", () => tooltip.hide());
            }}
          />
        </>
      )}
      <p className="muted mt-2 text-xs">
        Price direction is not predicted with similar skill; this outlook is about risk, not about whether the price goes up.
      </p>
    </ChartFrame>
  );
}
