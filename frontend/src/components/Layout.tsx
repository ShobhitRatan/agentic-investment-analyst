import { NavLink, Outlet, useLocation, useNavigate } from "react-router";

import { useUi } from "../store/ui";
import { TickerSearch } from "./TickerSearch";
import { Segmented, ThemeIcon } from "./ui";

const LINKS = [
  { to: "/", label: "Portfolio" },
  { to: "/ask", label: "Ask" },
  { to: "/funds", label: "Funds" },
  { to: "/stocks", label: "Stocks" },
  { to: "/backtest", label: "Backtest" },
  { to: "/track-record", label: "Track record" },
  { to: "/settings", label: "Settings" },
];

export function Layout() {
  const market = useUi((s) => s.market);
  const setMarket = useUi((s) => s.setMarket);
  const theme = useUi((s) => s.theme);
  const setTheme = useUi((s) => s.setTheme);
  const navigate = useNavigate();
  const { pathname } = useLocation();
  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="app-header-inner">
          <span className="app-title">Investment Analysis Agent</span>
          <nav aria-label="Main" className="app-nav">
            {LINKS.map((l) => (
              <NavLink
                key={l.to}
                to={l.to}
                end={l.to === "/"}
                className={({ isActive }) => {
                  const active = isActive || (l.to === "/" && pathname.startsWith("/portfolio")) || (l.to === "/stocks" && pathname.startsWith("/ticker"));
                  return `app-nav-link${active ? " is-active" : ""}`;
                }}
              >
                {l.label}
              </NavLink>
            ))}
          </nav>
          <div className="app-header-tools">
            <div className="app-search">
              <TickerSearch
                label="Find a stock"
                submitLabel="Go"
                placeholder="Find a company or ticker"
                onSelect={(symbol) => navigate(`/ticker/${encodeURIComponent(symbol)}`)}
              />
            </div>
            <Segmented
              label="Market"
              value={market}
              onChange={setMarket}
              options={[
                { value: "US", label: "US" },
                { value: "IN", label: "India" },
              ]}
            />
            <button
              type="button"
              className="theme-toggle"
              onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
            >
              <ThemeIcon theme={theme} />
              <span>{theme === "dark" ? "Light" : "Dark"}</span>
            </button>
          </div>
        </div>
      </header>
      <main className="app-main">
        <Outlet />
      </main>
    </div>
  );
}
