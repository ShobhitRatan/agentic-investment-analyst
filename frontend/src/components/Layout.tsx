import { NavLink, Outlet, useLocation, useNavigate } from "react-router";

import { useUi } from "../store/ui";
import { TickerSearch } from "./TickerSearch";
import { Segmented } from "./ui";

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
    <div className="min-h-dvh">
      <header className="border-b border-[var(--border)] bg-[var(--surface)]">
        <div className="gutter mx-auto flex max-w-7xl flex-wrap items-center gap-x-4 gap-y-3 py-3 2xl:max-w-[100rem]">
          <span className="font-semibold">Investment Analysis Agent</span>
          <nav aria-label="Main" className="scroll-x order-last flex w-full justify-between text-[13px] sm:order-none sm:w-auto sm:gap-1 sm:text-sm">
            {LINKS.map((l) => (
              <NavLink
                key={l.to}
                to={l.to}
                end={l.to === "/"}
                className={({ isActive }) => {
                  const active =
                    isActive ||
                    (l.to === "/stocks" && pathname.startsWith("/ticker")) ||
                    (l.to === "/" && pathname === "/portfolio");
                  return `tap shrink-0 whitespace-nowrap rounded-md px-1 py-1 sm:px-3 ${active ? "bg-[var(--page)] font-semibold" : "muted"}`;
                }}
              >
                {l.label}
              </NavLink>
            ))}
          </nav>
          <div className="flex w-full flex-wrap items-center justify-between gap-3 sm:ml-auto sm:w-auto">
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
      <main className="gutter mx-auto max-w-7xl py-4 sm:py-6 2xl:max-w-[100rem]">
        <Outlet />
      </main>
    </div>
  );
}
