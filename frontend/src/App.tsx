import { Route, Routes } from "react-router";

import { Layout } from "./components/Layout";
import { Backtest } from "./pages/Backtest";
import { Chat } from "./pages/Chat";
import { Funds } from "./pages/Funds";
import { Portfolio } from "./pages/Portfolio";
import { Settings } from "./pages/Settings";
import { Stocks } from "./pages/Stocks";
import { TickerDetail } from "./pages/TickerDetail";
import { TrackRecord } from "./pages/TrackRecord";

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Portfolio />} />
        <Route path="portfolio" element={<Portfolio />} />
        <Route path="ask" element={<Chat />} />
        <Route path="funds" element={<Funds />} />
        <Route path="stocks" element={<Stocks />} />
        <Route path="ticker" element={<Stocks />} />
        <Route path="ticker/:symbol" element={<TickerDetail />} />
        <Route path="backtest" element={<Backtest />} />
        <Route path="track-record" element={<TrackRecord />} />
        <Route path="settings" element={<Settings />} />
        <Route path="*" element={<p className="muted">Page not found.</p>} />
      </Route>
    </Routes>
  );
}
