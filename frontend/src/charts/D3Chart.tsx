import * as d3 from "d3";
import { useEffect, useRef } from "react";

import { useUi } from "../store/ui";
import { colors, type ChartColors } from "./theme";

export type Svg = d3.Selection<SVGSVGElement, unknown, null, undefined>;

export interface TooltipRow {
  value: string;
  label?: string;
  color?: string; // series key (a short line), never the text color
}

export interface Tooltip {
  show: (x: number, y: number, title: string, rows: TooltipRow[]) => void;
  hide: () => void;
}

export interface RenderContext {
  width: number;
  height: number;
  c: ChartColors;
  tooltip: Tooltip;
}

const TOUCH_TOOLTIP_MS = 3000;

/** On touch screens a tooltip stays for a moment after the finger lifts, so it can be read. */
function makeTooltip(container: HTMLDivElement, tip: HTMLDivElement, isTouch: () => boolean): Tooltip & { clear: () => void } {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const clear = () => {
    clearTimeout(timer);
    tip.style.display = "none";
  };
  return {
    clear,
    show(x, y, title, rows) {
      clearTimeout(timer);
      // textContent only: labels can come from API data
      tip.replaceChildren();
      const head = document.createElement("div");
      head.className = "tt-label";
      head.textContent = title;
      tip.appendChild(head);
      for (const row of rows) {
        const line = document.createElement("div");
        line.className = "tt-row";
        if (row.color) {
          const key = document.createElement("span");
          key.className = "tt-key";
          key.style.background = row.color;
          line.appendChild(key);
        }
        const value = document.createElement("span");
        value.className = "tt-value";
        value.textContent = row.value;
        line.appendChild(value);
        if (row.label) {
          const label = document.createElement("span");
          label.className = "tt-label";
          label.textContent = row.label;
          line.appendChild(label);
        }
        tip.appendChild(line);
      }
      tip.style.display = "block";
      const box = container.getBoundingClientRect();
      const w = tip.offsetWidth;
      const left = x + 14 + w > box.width ? x - 14 - w : x + 14;
      tip.style.left = `${Math.max(0, Math.min(left, box.width - w))}px`;
      tip.style.top = `${Math.max(0, y - 10)}px`;
    },
    hide() {
      clearTimeout(timer);
      if (isTouch()) timer = setTimeout(clear, TOUCH_TOOLTIP_MS);
      else clear();
    },
  };
}

interface Props {
  height: number;
  /** Below this width the chart scrolls sideways instead of shrinking further. */
  minWidth?: number;
  ariaLabel: string;
  /** May return a cleanup (e.g. unsubscribe from the hover bus); called before each redraw. */
  render: (svg: Svg, ctx: RenderContext) => void | (() => void);
  deps: unknown[];
}

/**
 * React owns the container; D3 owns everything inside the <svg>. Redraws on resize, on theme
 * change and when `deps` change.
 */
export function D3Chart({ height, minWidth, ariaLabel, render, deps }: Props) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const tipRef = useRef<HTMLDivElement>(null);
  const theme = useUi((s) => s.theme);
  const renderRef = useRef(render);
  useEffect(() => {
    renderRef.current = render; // latest render for ResizeObserver redraws
  });

  useEffect(() => {
    const wrap = wrapRef.current;
    const el = svgRef.current;
    const tipEl = tipRef.current;
    if (!wrap || !el || !tipEl) return;
    let touch = false;
    const tooltip = makeTooltip(wrap, tipEl, () => touch);
    // A tap sends no pointermove, which is what charts listen to: send one for them.
    const onDown = (e: PointerEvent) => {
      touch = e.pointerType === "touch";
      if (touch) e.target?.dispatchEvent(new PointerEvent("pointermove", e));
    };
    el.addEventListener("pointerdown", onDown);
    let cleanup: void | (() => void);
    const draw = () => {
      const width = el.getBoundingClientRect().width;
      if (width <= 0) return; // not laid out (e.g. tests); the table view still has the data
      const svg = d3.select(el);
      if (cleanup) cleanup();
      svg.selectAll("*").remove();
      svg.attr("viewBox", `0 0 ${width} ${height}`);
      cleanup = renderRef.current(svg, { width, height, c: colors(), tooltip });
    };
    const ro = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(() => draw());
    ro?.observe(el);
    draw();
    return () => {
      ro?.disconnect();
      el.removeEventListener("pointerdown", onDown);
      if (cleanup) cleanup();
      tooltip.clear();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [height, theme, ...deps]);

  return (
    <div className={minWidth ? "overflow-x-auto" : undefined}>
      <div ref={wrapRef} className="relative w-full" style={{ minWidth }}>
        <svg
          ref={svgRef}
          role="img"
          aria-label={ariaLabel}
          width="100%"
          height={height}
          className={minWidth ? "block" : "chart-svg block"}
        />
        <div ref={tipRef} className="chart-tooltip" style={{ display: "none" }} />
      </div>
    </div>
  );
}
