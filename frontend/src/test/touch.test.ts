import * as d3 from "d3";
import { afterEach, describe, expect, it, vi } from "vitest";

import { addTouch, type TouchState } from "../charts/touch";

/** Two marks side by side; the first opens something when clicked. */
function chart() {
  const node = document.body.appendChild(document.createElementNS("http://www.w3.org/2000/svg", "svg"));
  const calls: string[] = [];
  const opened = vi.fn();
  for (const [name, left] of [["a", 0], ["b", 100]] as const) {
    const mark = d3.select(node).append("rect").attr("id", name);
    mark.node()!.getBoundingClientRect = () => new DOMRect(left, 0, 50, 50);
    mark.on("pointermove", () => calls.push(`show ${name}`)).on("pointerleave", () => calls.push(`hide ${name}`));
    if (name === "a") mark.on("click", opened);
  }
  const state: TouchState = { touch: false, opens: false };
  const cleanup = addTouch(node, state);
  const tap = (at: Element, x: number, pointerType = "touch") => {
    at.dispatchEvent(new PointerEvent("pointerdown", { bubbles: true, clientX: x, clientY: 10, pointerType }));
    at.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  };
  return { node, state, calls, opened, tap, cleanup, a: node.querySelector("#a")!, b: node.querySelector("#b")! };
}

afterEach(() => document.body.replaceChildren());

describe("touch on charts", () => {
  it("shows the figures on the first tap and opens on the second", () => {
    const t = chart();
    t.tap(t.a, 10);
    expect(t.calls).toEqual(["show a"]);
    expect(t.state.opens).toBe(true);
    expect(t.opened).not.toHaveBeenCalled();
    t.tap(t.a, 10);
    expect(t.opened).toHaveBeenCalledOnce();
    t.cleanup();
  });

  it("uses the nearest mark, and hides only on a tap elsewhere", () => {
    const t = chart();
    t.tap(t.node, 90); // the empty space next to b
    t.tap(t.a, 10);
    expect(t.calls).toEqual(["show b", "hide b", "show a"]);
    t.tap(document.body, 500);
    expect(t.calls.at(-1)).toBe("hide a");
    t.cleanup();
  });

  it("leaves the mouse alone", () => {
    const t = chart();
    t.tap(t.a, 10, "mouse");
    expect(t.calls).toEqual([]);
    expect(t.opened).toHaveBeenCalledOnce();
    t.cleanup();
  });
});
