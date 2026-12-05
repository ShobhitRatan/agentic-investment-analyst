import * as d3 from "d3";

/** Order symbols so correlated ones sit together (greedy nearest-neighbor on 1 - correlation). */
export function clusterOrder(matrix: Record<string, Record<string, number>>): string[] {
  const symbols = Object.keys(matrix);
  if (symbols.length <= 2) return symbols;
  const avg = (s: string) => d3.mean(symbols.filter((t) => t !== s), (t) => matrix[s]?.[t] ?? 0) ?? 0;
  const order = [symbols.reduce((a, b) => (avg(a) >= avg(b) ? a : b))];
  const rest = new Set(symbols.filter((s) => s !== order[0]));
  while (rest.size) {
    const tail = order[order.length - 1] ?? "";
    let best = "";
    let bestCorr = -Infinity;
    for (const s of rest) {
      const v = matrix[tail]?.[s] ?? 0;
      if (v > bestCorr) [best, bestCorr] = [s, v];
    }
    order.push(best);
    rest.delete(best);
  }
  return order;
}
