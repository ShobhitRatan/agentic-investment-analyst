import { useNavigate } from "react-router";

import { StockAnalysis } from "../components/StockAnalysis";
import { TickerSearch } from "../components/TickerSearch";

/** Look up any company, and analyze the stocks on the watchlist. */
export function Stocks() {
  const navigate = useNavigate();
  return (
    <div className="space-y-6">
      <section className="card space-y-2">
        <h1 className="text-lg font-semibold">Stocks</h1>
        <p className="muted text-sm">Open any company's charts, or analyze the stocks on your watchlist below.</p>
        <TickerSearch
          label="Open a stock"
          submitLabel="Open"
          placeholder="Company or ticker, e.g. Apple or TCS"
          onSelect={(symbol) => navigate(`/ticker/${encodeURIComponent(symbol)}`)}
        />
      </section>
      <StockAnalysis />
    </div>
  );
}
