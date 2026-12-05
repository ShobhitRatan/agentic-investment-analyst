import { createStore } from "zustand/vanilla";

/**
 * Shared hover position (bar index) for charts on the same x axis (price + indicators).
 * Charts subscribe imperatively and redraw only their crosshair, so hovering never re-renders React.
 */
interface HoverState {
  index: number | null;
  setIndex: (index: number | null) => void;
}

export const hoverBus = createStore<HoverState>((set) => ({
  index: null,
  setIndex: (index) => set({ index }),
}));
