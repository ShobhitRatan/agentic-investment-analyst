import { useId, useState, type ReactNode } from "react";

export interface TableData {
  columns: string[];
  rows: (string | number)[][];
}

export interface LegendItem {
  label: string;
  color: string;
  kind?: "line" | "rect" | "dashed" | "symbol";
  symbol?: string;
}

interface Props {
  title: string;
  subtitle?: string;
  summary: string; // accessible text summary of what the chart shows
  table: TableData;
  legend?: LegendItem[];
  actions?: ReactNode;
  children: ReactNode;
}

/** Card with title, legend, the chart, and a "view as table" fallback (spec: every chart has one). */
export function ChartFrame({ title, subtitle, summary, table, legend, actions, children }: Props) {
  const [showTable, setShowTable] = useState(false);
  const id = useId();
  return (
    <section className="card" aria-labelledby={`${id}-title`}>
      <header className="mb-2 flex flex-wrap items-start justify-between gap-2">
        <div>
          <h3 id={`${id}-title`} className="text-sm font-semibold">
            {title}
          </h3>
          {subtitle && <p className="muted text-xs">{subtitle}</p>}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {actions}
          <button
            type="button"
            className="rounded-md border border-[var(--border)] px-2 py-1 text-xs"
            aria-pressed={showTable}
            onClick={() => setShowTable((v) => !v)}
          >
            {showTable ? "View as chart" : "View as table"}
          </button>
        </div>
      </header>
      {legend && legend.length > 1 && (
        <ul className="mb-2 flex flex-wrap gap-x-4 gap-y-1 text-xs" aria-label="Legend">
          {legend.map((item) => (
            <li key={item.label} className="muted flex items-center gap-1.5">
              <LegendKey item={item} />
              {item.label}
            </li>
          ))}
        </ul>
      )}
      <p className="sr-only">{summary}</p>
      {showTable ? <DataTable table={table} caption={title} /> : children}
    </section>
  );
}

function LegendKey({ item }: { item: LegendItem }) {
  if (item.kind === "symbol") {
    return (
      <span aria-hidden style={{ color: item.color }}>
        {item.symbol}
      </span>
    );
  }
  if (item.kind === "rect") {
    return <span aria-hidden className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: item.color }} />;
  }
  return (
    <span
      aria-hidden
      className="inline-block w-4"
      style={{ borderTop: `2px ${item.kind === "dashed" ? "dashed" : "solid"} ${item.color}` }}
    />
  );
}

export function DataTable({ table, caption }: { table: TableData; caption: string }) {
  return (
    <div className="max-h-80 overflow-auto">
      <table className="tabular w-full text-left text-xs">
        <caption className="sr-only">{caption}</caption>
        <thead className="sticky top-0 bg-[var(--surface)]">
          <tr>
            {table.columns.map((c) => (
              <th key={c} scope="col" className="muted border-b border-[var(--border)] px-2 py-1 font-medium whitespace-nowrap">
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {table.rows.map((row, i) => (
            <tr key={i} className="border-b border-[var(--border)] last:border-0">
              {row.map((cell, j) => (
                <td key={j} className={`px-2 py-1 ${String(cell).length > 40 ? "min-w-64" : "whitespace-nowrap"}`}>
                  {cell}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
