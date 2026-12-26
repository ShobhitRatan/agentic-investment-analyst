import * as d3 from "d3";

import { AGENT_NODES, NODE_LABEL, type AgentNode, type NodeState } from "../store/analysis";
import { SYMBOL } from "../lib/symbols";
import { ChartFrame } from "./ChartFrame";
import { D3Chart } from "./D3Chart";


const STATUS_LABEL = { pending: "waiting", running: "running", done: "done", failed: "failed" } as const;
const STATUS_ICON = { pending: SYMBOL.ellipsis, running: SYMBOL.dot, done: SYMBOL.check, failed: SYMBOL.cross } as const;

// Fixed DAG layout: column, row (analysts stacked in the middle of column 1)
const LAYOUT: Record<AgentNode, [number, number]> = {
  data: [0, 2],
  volatility: [1, 0],
  technical: [1, 1],
  fundamental: [1, 2],
  sentiment: [1, 3],
  forecast: [1, 4],
  risk: [2, 2],
  decision: [3, 2],
  critic: [4, 2],
  report: [5, 2],
};
const EDGES: [AgentNode, AgentNode][] = [
  ...(["volatility", "technical", "fundamental", "sentiment", "forecast"] as AgentNode[]).flatMap(
    (a): [AgentNode, AgentNode][] => [
      ["data", a],
      [a, "risk"],
    ],
  ),
  ["risk", "decision"],
  ["decision", "critic"],
  ["critic", "report"],
];

const HEIGHT = 250;

interface Props {
  ticker: string;
  states: Record<AgentNode, NodeState>;
  selected?: AgentNode | null;
  onSelect?: (node: AgentNode) => void;
}

/** Agent graph lighting up as nodes finish (from the SSE stream). Click a node to inspect it. */
export function AgentTimeline({ ticker, states, selected, onSelect }: Props) {
  const done = AGENT_NODES.filter((n) => states[n].status === "done").length;
  const summary = `${ticker}: ${done} of ${AGENT_NODES.length} agents finished.`;
  const table = {
    columns: ["Agent", "Status", "Time", "Runs"],
    rows: AGENT_NODES.map((n) => [
      NODE_LABEL[n],
      STATUS_LABEL[states[n].status],
      states[n].elapsedMs != null ? `${((states[n].elapsedMs ?? 0) / 1000).toFixed(1)} s` : SYMBOL.dash,
      states[n].runs,
    ]),
  };
  return (
    <ChartFrame
      title={`Agents: ${ticker}`}
      subtitle="Data, then five analysts in parallel, risk, decision, a number-checking critic (which can send the decision back) and the report"
      summary={summary}
      table={table}
    >
      <D3Chart
        height={HEIGHT}
        minWidth={690} // six columns of readable names; narrower screens scroll it sideways
        ariaLabel={summary}
        deps={[states, selected, ticker]}
        render={(svg, { width, c }) => {
          const cols = 6;
          const colW = width / cols;
          const rowH = 44;
          const nodeW = Math.min(118, colW - 12);
          const nodeH = 30;
          const pos = (n: AgentNode) => {
            const [col, row] = LAYOUT[n];
            return { x: colW * col + colW / 2, y: 20 + row * rowH + nodeH / 2 };
          };
          const statusColor = (s: NodeState["status"]) =>
            s === "done" ? c.action.buy : s === "failed" ? c.action.sell : s === "running" ? c.series[0] : c.axis;

          svg
            .append("g")
            .selectAll("path")
            .data(EDGES)
            .join("path")
            .attr("d", ([a, b]) => {
              const p = pos(a);
              const q = pos(b);
              const x1 = p.x + nodeW / 2;
              const x2 = q.x - nodeW / 2;
              const mid = (x1 + x2) / 2;
              return `M${x1},${p.y} C${mid},${p.y} ${mid},${q.y} ${x2},${q.y}`;
            })
            .attr("fill", "none")
            .attr("stroke", ([a]) => (states[a].status === "done" ? c.ink2 : c.grid))
            .attr("stroke-width", 1.5);
          // the critic's "revise" loop back to the decision node
          const d = pos("decision");
          const k = pos("critic");
          svg
            .append("path")
            .attr("d", `M${k.x},${k.y + nodeH / 2} C${k.x},${k.y + 34} ${d.x},${d.y + 34} ${d.x},${d.y + nodeH / 2}`)
            .attr("fill", "none")
            .attr("stroke", states.critic.runs > 1 ? c.series[1] : c.grid)
            .attr("stroke-width", 1.5);
          svg
            .append("text")
            .attr("x", (d.x + k.x) / 2)
            .attr("y", d.y + 44)
            .attr("text-anchor", "middle")
            .attr("font-size", 10)
            .attr("fill", c.ink2)
            .text(states.critic.runs > 1 ? `revised ${states.critic.runs - 1}x` : "revise");

          const nodes = svg
            .append("g")
            .selectAll("g")
            .data(AGENT_NODES)
            .join("g")
            .attr("transform", (n) => `translate(${pos(n).x - nodeW / 2},${pos(n).y - nodeH / 2})`)
            .attr("role", "button")
            .attr("tabindex", 0)
            .attr("aria-label", (n) => `${NODE_LABEL[n]}: ${STATUS_LABEL[states[n].status]}`)
            .style("cursor", onSelect ? "pointer" : "default")
            .on("click", (_, n) => onSelect?.(n))
            .on("keydown", (event: KeyboardEvent, n) => {
              if (event.key === "Enter" || event.key === " ") onSelect?.(n);
            });
          nodes
            .append("rect")
            .attr("width", nodeW)
            .attr("height", nodeH)
            .attr("rx", 6)
            .attr("fill", c.surface)
            .attr("stroke", (n) => (n === selected ? c.ink : statusColor(states[n].status)))
            .attr("stroke-width", (n) => (n === selected ? 2.5 : 1.5));
          nodes
            .append("text")
            .attr("x", 10)
            .attr("y", nodeH / 2 + 4)
            .attr("font-size", 12)
            .attr("fill", (n) => statusColor(states[n].status))
            .text((n) => STATUS_ICON[states[n].status]);
          nodes
            .append("text")
            .attr("x", 24)
            .attr("y", nodeH / 2 + 4)
            .attr("font-size", 11)
            .attr("fill", c.ink)
            .text((n) => NODE_LABEL[n]);
          // running nodes pulse
          nodes
            .filter((n) => states[n].status === "running")
            .select("rect")
            .append("animate")
            .attr("attributeName", "stroke-opacity")
            .attr("values", "1;0.3;1")
            .attr("dur", "1.2s")
            .attr("repeatCount", "indefinite");
          void d3;
        }}
      />
    </ChartFrame>
  );
}
