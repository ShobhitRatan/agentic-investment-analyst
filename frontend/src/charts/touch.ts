/**
 * Touch for charts written for a mouse. Charts show their figures on "pointermove", hide them on
 * "pointerleave" and may open something on "click". On a touch screen this makes
 *   - a tap show the figures of the mark under the finger, or of the nearest one,
 *   - a sideways drag move from mark to mark,
 *   - the figures stay until a tap somewhere else,
 *   - the first tap on a mark that opens something only show its figures; the second one opens it.
 */
interface D3Listener {
  type: string;
}

const listens = (el: Element, type: string) =>
  ((el as Element & { __on?: D3Listener[] }).__on ?? []).some((on) => on.type === type);

function markAt(svg: SVGSVGElement, el: Element | null, x: number, y: number): Element | null {
  for (let at = el; at && at !== svg && svg.contains(at); at = at.parentElement) {
    if (listens(at, "pointermove")) return at;
    if ((at as { __on?: unknown }).__on) return null; // has a touch behavior of its own, like the zoom brush
  }
  let best: Element | null = null;
  let bestDistance = Infinity;
  for (const mark of svg.querySelectorAll("*")) {
    if (!listens(mark, "pointermove")) continue;
    const r = mark.getBoundingClientRect();
    const distance = Math.hypot(Math.max(r.left - x, 0, x - r.right), Math.max(r.top - y, 0, y - r.bottom));
    if (distance < bestDistance) [best, bestDistance] = [mark, distance];
  }
  return best;
}

export interface TouchState {
  /** The last pointer was a finger. */
  touch: boolean;
  /** The mark whose figures are shown opens something when tapped again. */
  opens: boolean;
}

/** Returns a cleanup. */
export function addTouch(svg: SVGSVGElement, state: TouchState): () => void {
  let shown: Element | null = null;
  let dragging = false;
  let firstTap = false;

  const send = (type: string, to: Element, e: PointerEvent) =>
    to.dispatchEvent(
      new PointerEvent(type, { clientX: e.clientX, clientY: e.clientY, pointerId: e.pointerId, pointerType: "touch" }),
    );
  const leave = (e: PointerEvent) => {
    if (shown?.isConnected) send("pointerleave", shown, e);
    shown = null;
  };
  const show = (mark: Element, e: PointerEvent) => {
    if (shown && shown !== mark) leave(e);
    shown = mark;
    state.opens = listens(mark, "click");
    send("pointermove", mark, e);
  };

  const onDown = (e: PointerEvent) => {
    state.touch = e.pointerType === "touch";
    if (!state.touch) return;
    const mark = markAt(svg, e.target as Element, e.clientX, e.clientY);
    dragging = mark !== null;
    firstTap = mark !== null && mark !== shown;
    if (mark) show(mark, e);
  };
  // The browser keeps sending a finger's events to the mark it started on: pass them to the one below it.
  const onMove = (e: PointerEvent) => {
    if (!e.isTrusted || e.pointerType !== "touch" || !dragging) return;
    e.stopPropagation();
    const mark = markAt(svg, document.elementFromPoint(e.clientX, e.clientY), e.clientX, e.clientY);
    if (mark) show(mark, e);
  };
  const onLeave = (e: PointerEvent) => {
    if (e.isTrusted && e.pointerType === "touch") e.stopPropagation(); // keep the figures readable
  };
  const onClick = (e: MouseEvent) => {
    if (state.touch && firstTap) e.stopPropagation();
    firstTap = false;
  };
  const onOutside = (e: PointerEvent) => {
    if (shown && !svg.contains(e.target as Node)) leave(e);
  };

  svg.addEventListener("pointerdown", onDown);
  svg.addEventListener("pointermove", onMove, true);
  svg.addEventListener("pointerleave", onLeave, true);
  svg.addEventListener("click", onClick, true);
  document.addEventListener("pointerdown", onOutside);
  return () => {
    svg.removeEventListener("pointerdown", onDown);
    svg.removeEventListener("pointermove", onMove, true);
    svg.removeEventListener("pointerleave", onLeave, true);
    svg.removeEventListener("click", onClick, true);
    document.removeEventListener("pointerdown", onOutside);
  };
}
