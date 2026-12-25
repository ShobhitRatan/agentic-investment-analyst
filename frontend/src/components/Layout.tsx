import { NavLink, Outlet, useLocation, useNavigate } from "react-router";

import { useUi } from "../store/ui";
import { TickerSearch } from "./TickerSearch";
import { Segmented } from "./ui";

const LINKS = [
  { to: "/", label: "Dashboard" },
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
    <div className="min-h-screen">
      <header className="border-b border-[var(--border)] bg-[var(--surface)]">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-4 px-4 py-3">
          <span className="font-semibold">Investment Analysis Agent</span>
          <nav aria-label="Main" className="flex gap-1 text-sm">
            {LINKS.map((l) => (
              <NavLink
                key={l.to}
                to={l.to}
                end={l.to === "/"}

                className={({ isActive }) => {
                  const active = isActive || (l.to === "/stocks" && pathname.startsWith("/ticker"));
                  return `rounded-md px-3 py-1 ${active ? "bg-[var(--page)] font-semibold" : "muted"}`;
                }}
              >
                {l.label}
              </NavLink>
            ))}
          </nav>
          <div className="ml-auto flex flex-wrap items-center gap-3">
            <TickerSearch
              label="Find a stock"
              submitLabel="Go"
              placeholder="Find a company or ticker"
              onSelect={(symbol) => navigate(`/ticker/${encodeURIComponent(symbol)}`)}
            />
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
              className="rounded-md border border-[var(--border)] px-3 py-1 text-sm"
              onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
            >
              {theme === "dark" ? "Light" : "Dark"}
            </button>
          </div>
        </div>
      </header>
      <main className="mx-auto max-w-7xl px-4 py-6">
        <Outlet />
      </main>
    </div>
  );
}
