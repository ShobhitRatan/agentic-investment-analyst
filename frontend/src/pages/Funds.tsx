import { useState } from "react";
import { Link, useSearchParams } from "react-router";
import { useQuery } from "@tanstack/react-query";

import { FundHistoryChart, FundMovesChart, RankBarsChart } from "../charts/FundCharts";
import { ErrorBox, Loading, Stat } from "../components/ui";
import { compact, date, pct } from "../lib/format";
import { useUi } from "../store/ui";

type Overview = {
  report_date: string | null;
  funds: { id: string; name: string; value: number; report_date: string }[];
  popular: { symbol: string; name: string; funds: number; value: number }[];
  moves: { symbol: string; name: string; bought: number; sold: number }[];
  note: string;
};

type FundDetail = {
  id: string;
  name: string;
  report_date: string;
  filed: string;
  holdings: { symbol: string | null; name: string; value: number; share: number; previous_share: number }[];
  history: { report_date: string; value: number; positions: number }[];
};

async function getJson<T>(url: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) throw new Error("Could not load fund reports");
  return (await response.json()) as T;
}

const dollars = (value: number) => `$${compact(value)}`;

export function Funds() {
  const market = useUi((s) => s.market);
  const overview = useQuery({ queryKey: ["funds-overview"], queryFn: () => getJson<Overview>("/api/funds"), enabled: market === "US" });
  const [params, setParams] = useSearchParams();
  const [fundId, setFundId] = useState<string | null>(null);
  const funds = overview.data?.funds ?? [];
  const largest = funds.reduce<(typeof funds)[number] | undefined>((best, row) => (!best || row.value > best.value ? row : best), undefined);
  const requested = fundId ?? params.get("fund");
  const selected = requested && funds.some((row) => row.id === requested) ? requested : (largest?.id ?? "");
  const detail = useQuery({
    queryKey: ["fund", selected],
    queryFn: () => getJson<FundDetail>(`/api/funds/fund/${selected}`),
    enabled: market === "US" && Boolean(selected),
  });

  if (market !== "US") {
    return (
      <section className="card space-y-2">
        <p className="eyebrow">13F reports</p>
        <h1 className="page-title">Funds</h1>
        <p className="muted mt-2 text-sm">13F reports cover US-listed shares. Switch the market to US to see them.</p>
      </section>
    );
  }

  const fund = detail.data;
  const latest = fund?.history[fund.history.length - 1];
  const top = fund?.holdings.slice(0, 15) ?? [];
  const topShare = top.slice(0, 10).reduce((sum, row) => sum + row.share, 0);
  const popular = overview.data?.popular ?? [];

  return (
    <div className="space-y-4">
      <section>
        <p className="eyebrow">13F reports</p>
        <h1 className="page-title">What large investors hold</h1>
        {overview.data && (
          <p className="muted mt-2 max-w-2xl text-sm">
            From the newest 13F reports of {overview.data.funds.length} large US investors, for the quarter ending{" "}
            {date(overview.data.report_date)}. {overview.data.note}
          </p>
        )}
      </section>
      {overview.isLoading && <Loading label="Loading fund reports" />}
      {overview.error && <ErrorBox error={overview.error} title="Could not load fund reports" />}
      {overview.data && (
        <>
          <div className="grid grid-cols-1 items-start gap-4 lg:grid-cols-2">
            <RankBarsChart
              title="Stocks held by the most funds"
              subtitle={`Number of funds, out of ${overview.data.funds.length}. Select a stock to open it.`}
              valueLabel="Funds holding it"
              columns={["Company", "Ticker", "Funds", "Value held together"]}
              bars={popular.map((row) => ({
                key: row.symbol,
                name: row.name,
                value: row.funds,
                label: String(row.funds),
                tooltip: [
                  { value: `${row.funds} of ${overview.data.funds.length}`, label: "funds hold it" },
                  { value: dollars(row.value), label: "held together" },
                ],
              }))}
            />
            <FundMovesChart
              moves={overview.data.moves}
              subtitle={`Funds that raised or cut their number of shares in the quarter ending ${date(overview.data.report_date)}. Largest differences only.`}
            />
          </div>
          <section className="space-y-4" aria-label="One fund">
            <div className="card flex flex-wrap items-end justify-between gap-4">
              <label className="min-w-0 text-sm font-semibold">
                Look at one fund
                <select
                  className="input mt-1 block w-full max-w-full font-normal"
                  aria-label="Look at one fund"
                  value={selected}
                  onChange={(event) => {
                    setFundId(event.target.value);
                    setParams({ fund: event.target.value }, { replace: true });
                  }}
                >
                  {overview.data.funds.map((row) => (
                    <option key={row.id} value={row.id}>
                      {row.name}
                    </option>
                  ))}
                </select>
              </label>
              {fund && latest && (
                <div className="flex flex-wrap gap-x-8 gap-y-3">
                  <Stat label="Reported shares" value={dollars(latest.value)} hint={`filed ${date(fund.filed)}`} />
                  <Stat label="Positions" value={latest.positions.toLocaleString("en-US")} />
                  <Stat label="Largest 10 positions" value={pct(topShare, 0)} hint="of the reported shares" />
                </div>
              )}
            </div>
            {detail.isLoading && <Loading label="Loading this fund" />}
            {detail.error && <ErrorBox error={detail.error} title="Could not load this fund" />}
            {fund && (
              <div className="grid grid-cols-1 items-start gap-4 lg:grid-cols-2">
                <RankBarsChart
                  title={`Largest positions of ${fund.name}`}
                  subtitle="Share of the fund's reported shares by value, so it also moves with prices."
                  valueLabel={`Quarter ending ${date(fund.report_date)}`}
                  markerLabel="A quarter earlier"
                  columns={["Company", "Ticker", "Share of fund", "A quarter earlier"]}
                  bars={top.map((row, index) => ({
                    key: row.symbol ?? `${index}`,
                    name: row.name,
                    value: row.share,
                    marker: row.previous_share,
                    label: pct(row.share),
                    tooltip: [
                      { value: pct(row.share), label: "of the fund" },
                      { value: row.previous_share === 0 ? "not held" : pct(row.previous_share), label: "a quarter earlier" },
                      { value: dollars(row.value), label: "value" },
                    ],
                  }))}
                />
                <FundHistoryChart title={`Reported shares of ${fund.name}`} history={fund.history} format={dollars} />
              </div>
            )}
            <p className="muted text-xs">
              Want to know more?{" "}
              <Link to="/ask" className="underline underline-offset-2">
                Ask about this fund
              </Link>
              , for example whether it holds a certain stock.
            </p>
          </section>
        </>
      )}
    </div>
  );
}
