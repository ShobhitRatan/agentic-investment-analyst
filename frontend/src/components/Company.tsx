import { useQuery } from "@tanstack/react-query";
import { type ReactNode, useState } from "react";

import { useFundamentals } from "../api/hooks";
import { compact, date, num, pct } from "../lib/format";
import { Loading, Stat } from "./ui";

type Facts = {
  name: string | null;
  quote_type: string | null;
  description: string | null;
  sector: string | null;
  industry: string | null;
  headquarters: string | null;
  website: string | null;
  employees: number | null;
  chief_executive: string | null;
  currency: string | null;
  revenue: number | null;
  net_income: number | null;
  ebitda: number | null;
  gross_margin: number | null;
  operating_margin: number | null;
  total_cash: number | null;
  total_debt: number | null;
  year_high: number | null;
  year_low: number | null;
};

type Slice = { name: string; value: number; share: number };
type Customer = { name: string; named: boolean; share_low: number; share_high: number };

export type Profile = {
  symbol: string;
  facts: Facts | null;
  founded: string | null;
  founded_source: string | null;
  segments: string[];
  annual_report: {
    form: string;
    filed: string;
    period_end: string;
    url: string;
    currency: string | null;
    revenue: number | null;
    business_lines: Slice[];
    business_basis: string | null;
    regions: Slice[];
    customers: Customer[];
  } | null;
};

const MAX_BARS = 7;
const SYMBOLS: Record<string, string> = { USD: "$", INR: "\u20b9", EUR: "\u20ac", GBP: "\u00a3" };

function useProfile(ticker: string) {
  return useQuery({
    queryKey: ["profile", ticker],
    queryFn: async (): Promise<Profile> => {
      const response = await fetch(`/api/market/${encodeURIComponent(ticker)}/profile`);
      if (!response.ok) throw new Error("Could not load the company profile");
      return (await response.json()) as Profile;
    },
    staleTime: 60 * 60 * 1000,
  });
}

/** Large amount in its own currency. Reported figures can be in a different currency from the share price. */
function amount(value: number | null | undefined, symbol: string): string {
  if (value == null) return "n/a";
  return `${value < 0 ? "-" : ""}${symbol}${compact(Math.abs(value))}`;
}

function symbolFor(currency: string | null | undefined, fallback: string): string {
  return currency ? (SYMBOLS[currency] ?? `${currency} `) : fallback;
}

const isCompany = (type: string | null | undefined) => (type ?? "EQUITY").toUpperCase() === "EQUITY";

export function Section({ id, title, aside, children }: { id: string; title: string; aside?: ReactNode; children: ReactNode }) {
  return (
    <section id={id} className="page-section" aria-label={title}>
      <div className="section-head">
        <h2 className="section-title">{title}</h2>
        {aside && <div className="flex flex-wrap items-center gap-3">{aside}</div>}
      </div>
      <div className="space-y-4">{children}</div>
    </section>
  );
}

/** Detail most readers skip. Content mounts on open so charts measure a visible container. */
export function Toggle({ label, children }: { label: string; children: ReactNode }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="space-y-4">
      <button type="button" className="btn btn-quiet" aria-expanded={open} onClick={() => setOpen(!open)}>
        {open ? "Hide" : "Show"} {label}
      </button>
      {open && children}
    </div>
  );
}

export function CompanyHeader({
  ticker,
  exchange,
  price,
  change,
  asOf,
}: {
  ticker: string;
  exchange: string;
  price: string;
  change: number | null;
  asOf: string;
}) {
  const facts = useProfile(ticker).data?.facts;
  const company = isCompany(facts?.quote_type);
  const links = [
    ["overview", "Overview"],
    ...(company
      ? [
          ["business", "Business"],
          ["financials", "Financials"],
        ]
      : []),
    ["price", "Price"],
    ["outlook", "Outlook"],
    ["funds", "Funds"],
    ["analysis", "Analysis"],
  ];
  return (
    <header>
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="min-w-0">
          <p className="eyebrow">
            {ticker} · {exchange}
          </p>
          <h1 className="page-title mt-1">{facts?.name ?? ticker}</h1>
          {facts?.sector && <p className="muted mt-1 text-sm">{[facts.sector, facts.industry].filter(Boolean).join(" · ")}</p>}
        </div>
        <div className="company-price">
          <div className="company-price-value">{price}</div>
          <p className="text-sm">
            {change != null && <span className={change < 0 ? "trend-down" : "trend-up"}>{pct(change, 2, true)} on the day</span>}{" "}
            <span className="muted">· close {asOf}</span>
          </p>
        </div>
      </div>
      <nav className="section-nav" aria-label="On this page">
        {links.map(([id, label]) => (
          <a key={id} href={`#${id}`} className="prompt-chip">
            {label}
          </a>
        ))}
      </nav>
    </header>
  );
}

export function CompanyMetrics({ ticker, currencySymbol }: { ticker: string; currencySymbol: string }) {
  const fundamentals = useFundamentals(ticker);
  const profile = useProfile(ticker);
  const f = fundamentals.data;
  const facts = profile.data?.facts;
  if (fundamentals.isLoading || profile.isLoading) return <Loading label="Loading key figures" />;
  if (!f && !facts) return <p className="muted text-sm">Key figures are unavailable right now.</p>;
  const reported = symbolFor(facts?.currency, currencySymbol);
  const range =
    facts?.year_low != null && facts.year_high != null
      ? `${currencySymbol}${num(facts.year_low, 0)} to ${currencySymbol}${num(facts.year_high, 0)}`
      : "n/a";
  if (!isCompany(facts?.quote_type)) {
    return (
      <section className="card stat-grid" aria-label="Key figures">
        <Stat label="52-week range" value={range} />
        {f?.dividend_yield != null && <Stat label="Dividend yield" value={pct(f.dividend_yield, 2)} />}
      </section>
    );
  }
  return (
    <section className="card stat-grid" aria-label="Key figures">
      <Stat label="Market value" value={amount(f?.market_cap, currencySymbol)} />
      <Stat label="Revenue" value={amount(facts?.revenue, reported)} hint="past 12 months" />
      <Stat label="Net profit" value={amount(facts?.net_income, reported)} hint="past 12 months" />
      <Stat label="Revenue growth" value={pct(f?.revenue_growth, 1, true)} hint="latest quarter, from a year earlier" />
      <Stat label="Profit margin" value={pct(f?.profit_margin)} hint="profit kept from each sale" />
      <Stat label="Price to earnings" value={num(f?.trailing_pe, 1)} hint="past 12 months" />
      <Stat label="Dividend yield" value={pct(f?.dividend_yield, 2)} />
      <Stat label="52-week range" value={range} />
    </section>
  );
}

export function CompanyOverview({ ticker }: { ticker: string }) {
  const [open, setOpen] = useState(false);
  const { data, isLoading } = useProfile(ticker);
  const next = useFundamentals(ticker).data?.next_earnings_date;
  const facts = data?.facts;
  if (isLoading) return <Loading label="Loading company overview" />;
  const company = isCompany(facts?.quote_type);
  const rows: [string, ReactNode][] = [
    ["Founded", data?.founded],
    ["Headquarters", facts?.headquarters],
    ["Chief executive", facts?.chief_executive],
    ["Employees", facts?.employees?.toLocaleString("en-US")],
    ["Next earnings", next ? date(next) : null],
    [
      "Website",
      facts?.website ? (
        <a className="underline underline-offset-2" href={facts.website} target="_blank" rel="noreferrer">
          {facts.website.replace(/^https?:\/\/(www\.)?/, "").replace(/\/$/, "")}
        </a>
      ) : null,
    ],
  ];
  const long = (facts?.description?.length ?? 0) > 420;
  return (
    <Section id="overview" title="Overview">
      <div className={`card ${company ? "overview-grid" : ""}`}>
        <div>
          <p className={`company-description ${long && !open ? "is-clamped" : ""}`}>
            {facts?.description ?? (company ? "No company description is available from the data provider." : "This is a fund or an index, not a single company.")}
          </p>
          {long && (
            <button type="button" className="text-link mt-2" aria-expanded={open} onClick={() => setOpen(!open)}>
              {open ? "Show less" : "Read more"}
            </button>
          )}
        </div>
        {company && (
          <dl className="fact-list">
            {rows.map(([label, value]) => (
              <div key={label}>
                <dt>{label}</dt>
                <dd>{value ?? <span className="muted">Not available</span>}</dd>
              </div>
            ))}
          </dl>
        )}
      </div>
      {data?.founded && (
        <p className="muted text-xs">
          {data.founded_source === "Yahoo Finance"
            ? "Company details from Yahoo Finance."
            : `Founding date from ${data.founded_source}. Other details from Yahoo Finance.`}
        </p>
      )}
    </Section>
  );
}

const share = (value: number) => (value < 0.005 ? "<1%" : pct(value, 0));

function Split({ title, rows, symbol, missing }: { title: string; rows: Slice[]; symbol: string; missing: string }) {
  const rest = rows.length > MAX_BARS + 1 ? rows.slice(MAX_BARS) : [];
  const shown = rest.length
    ? [
        ...rows.slice(0, MAX_BARS),
        {
          name: `${rest.length} smaller lines`,
          value: rest.reduce((sum, row) => sum + row.value, 0),
          share: rest.reduce((sum, row) => sum + row.share, 0),
        },
      ]
    : rows;
  return (
    <section className="card" aria-label={title}>
      <h3 className="font-semibold">{title}</h3>
      {rows.length === 0 ? (
        <p className="muted mt-2 text-sm">{missing}</p>
      ) : (
        <ul className="split-list">
          {shown.map((row) => (
            <li key={row.name}>
              <div className="split-label">
                <span>{row.name}</span>
                <span className="tabular whitespace-nowrap">
                  <strong>{share(row.share)}</strong> <span className="muted">{amount(row.value, symbol)}</span>
                </span>
              </div>
              <div className="bar-track">
                <div className="bar-fill" style={{ width: `${Math.max(0.5, Math.min(100, row.share * 100))}%` }} />
              </div>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

function SegmentNames({ names }: { names: string[] }) {
  return (
    <section className="card" aria-label="Lines of business">
      <h3 className="font-semibold">Lines of business</h3>
      <ul className="customer-list">
        {names.map((name) => (
          <li key={name}>{name}</li>
        ))}
      </ul>
      <p className="muted mt-3 text-xs">Names from Yahoo Finance's company description. It does not give each one's share of sales.</p>
    </section>
  );
}

export function CompanyBusiness({ ticker }: { ticker: string }) {
  const { data, isLoading, error } = useProfile(ticker);
  if (isLoading) return <Loading label="Reading the annual report" />;
  if (!isCompany(data?.facts?.quote_type)) return null;
  const report = data?.annual_report;
  const segments = data?.segments ?? [];
  if (error || !report) {
    return (
      <Section id="business" title="Business">
        {segments.length > 0 && <SegmentNames names={segments} />}
        <p className="card text-sm">
          Sales by business line, region, and customer come from annual reports filed with the US regulator (SEC). No annual report could be
          loaded for this company.{segments.length === 0 && " The overview above describes what it does."}
        </p>
      </Section>
    );
  }
  const symbol = symbolFor(report.currency, "");
  return (
    <Section id="business" title="Business">
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {report.business_lines.length === 0 && segments.length > 0 ? (
          <SegmentNames names={segments} />
        ) : (
          <Split
            title="Lines of business"
            rows={report.business_lines}
            symbol={symbol}
            missing="The report's data does not give a split that adds up to total sales. The overview above describes what the company sells."
          />
        )}
        <Split
          title="Where it sells"
          rows={report.regions}
          symbol={symbol}
          missing="The report's data does not give a regional split that adds up to total sales."
        />
      </div>
      <section className="card" aria-label="Key customers">
        <h3 className="font-semibold">Key customers</h3>
        {report.customers.length === 0 ? (
          <p className="muted mt-2 text-sm">
            No customer's share of sales was found in the report's data. Companies generally only have to report customers that make up 10% or
            more of sales.
          </p>
        ) : (
          <ul className="customer-list">
            {report.customers.map((row) => (
              <li key={row.name}>
                <span>{row.named ? row.name : `Not named; listed as "${row.name}"`}</span>
                <span className="tabular whitespace-nowrap">
                  <strong>{row.share_low === row.share_high ? pct(row.share_high, 0) : `${pct(row.share_low, 0)} to ${pct(row.share_high, 0)}`}</strong>{" "}
                  <span className="muted">of sales</span>
                </span>
              </li>
            ))}
          </ul>
        )}
      </section>
      <p className="muted text-xs">
        From the{" "}
        <a className="underline underline-offset-2" href={report.url} target="_blank" rel="noreferrer">
          annual report ({report.form})
        </a>{" "}
        for the year ending {date(report.period_end)}, filed {date(report.filed)}. Total sales that year: {amount(report.revenue, symbol)}.
      </p>
    </Section>
  );
}

export function CompanyFinancials({ ticker, currencySymbol }: { ticker: string; currencySymbol: string }) {
  const { data: profile } = useProfile(ticker);
  const { data: f } = useFundamentals(ticker);
  const facts = profile?.facts;
  if ((!f && !facts) || !isCompany(facts?.quote_type)) return null;
  const reported = symbolFor(facts?.currency, currencySymbol);
  const groups: [string, [string, string][]][] = [
    [
      "Profitability",
      [
        // Banks have no gross margin; the provider sends 0 for them.
        ["Gross margin", facts?.gross_margin ? pct(facts.gross_margin) : "n/a"],
        ["Operating margin", facts?.operating_margin ? pct(facts.operating_margin) : "n/a"],
        ["EBITDA", amount(facts?.ebitda, reported)],
        ["Return on equity", pct(f?.return_on_equity)],
      ],
    ],
    [
      "Financial strength",
      [
        ["Cash", amount(facts?.total_cash, reported)],
        ["Debt", amount(facts?.total_debt, reported)],
        ["Debt to equity", num(f?.debt_to_equity, 2)],
        ["Free cash flow", amount(f?.free_cash_flow, reported)],
      ],
    ],
    [
      "Growth and valuation",
      [
        ["Earnings growth", pct(f?.earnings_growth, 1, true)],
        ["Forward price to earnings", num(f?.forward_pe, 1)],
        ["Price to book", num(f?.price_to_book, 2)],
      ],
    ],
  ];
  return (
    <Section id="financials" title="Financials">
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        {groups.map(([title, rows]) => (
          <section key={title} className="card" aria-label={title}>
            <h3 className="font-semibold">{title}</h3>
            <dl className="fact-list mt-2">
              {rows.map(([label, value]) => (
                <div key={label}>
                  <dt>{label}</dt>
                  <dd className="tabular">{value}</dd>
                </div>
              ))}
            </dl>
          </section>
        ))}
      </div>
    </Section>
  );
}
