import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import { CompanyBusiness, CompanyMetrics, CompanyOverview, type Profile } from "../components/Company";
import { BusinessQuality } from "../components/Screen";

vi.mock("../api/hooks", () => ({
  useFundamentals: () => ({ data: { market_cap: 3.1e12, trailing_pe: 30, profit_margin: 0.25, revenue_growth: 0.08 }, isLoading: false }),
}));

const facts = {
  name: "Example Ltd",
  quote_type: "EQUITY",
  description: "Example makes things. ".repeat(40),
  sector: "Technology",
  industry: "Software",
  headquarters: "Pune, India",
  website: "https://www.example.com/",
  employees: 1200,
  chief_executive: null,
  currency: "INR",
  revenue: 5e10,
  net_income: -2e9,
  ebitda: null,
  gross_margin: 0,
  operating_margin: 0.2,
  total_cash: null,
  total_debt: null,
  year_high: 200,
  year_low: 100,
};

const report: Profile["annual_report"] = {
  form: "10-K",
  filed: "2026-02-01",
  period_end: "2025-12-31",
  url: "https://www.sec.gov/x",
  currency: "USD",
  revenue: 1e9,
  business_lines: Array.from({ length: 10 }, (_, i) => ({ name: `Line ${i}`, value: 1e8, share: 0.1 })),
  business_basis: "products",
  regions: [],
  customers: [
    { name: "Big Buyer Inc.", named: true, share_low: 0.25, share_high: 0.25 },
    { name: "Customer B", named: false, share_low: 0.1, share_high: 0.1 },
  ],
};

function show(node: React.ReactNode, profile: Partial<Profile>) {
  const body = { symbol: "EX", facts, founded: "1981", founded_source: "Wikidata", segments: [], annual_report: null, ...profile };
  vi.stubGlobal("fetch", vi.fn(async () => ({ ok: true, json: async () => body })));
  render(<QueryClientProvider client={new QueryClient()}>{node}</QueryClientProvider>);
}

describe("company page", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("shows reported figures in the reporting currency, not the share price currency", async () => {
    show(<CompanyMetrics ticker="EX" currencySymbol="$" />, {});
    expect(await screen.findByText("\u20b950B")).toBeInTheDocument();
    expect(screen.getByText("-\u20b92B")).toBeInTheDocument();
    expect(screen.getByText("$3.1T")).toBeInTheDocument();
  });

  it("says when a fact is missing and expands the description", async () => {
    show(<CompanyOverview ticker="EX" />, {});
    expect(await screen.findByText("Pune, India")).toBeInTheDocument();
    expect(screen.getByText("Chief executive").parentElement).toHaveTextContent("Not available");
    await userEvent.click(screen.getByRole("button", { name: "Read more" }));
    expect(screen.getByRole("button", { name: "Show less" })).toBeInTheDocument();
  });

  it("groups small business lines and is plain about unnamed customers", async () => {
    show(<CompanyBusiness ticker="EX" />, { annual_report: report });
    expect(await screen.findByText("3 smaller lines")).toBeInTheDocument();
    expect(screen.getByText("Big Buyer Inc.")).toBeInTheDocument();
    expect(screen.getByText('Not named; listed as "Customer B"')).toBeInTheDocument();
    expect(screen.getByText(/does not give a regional split/)).toBeInTheDocument();
  });

  it("explains a missing annual report instead of leaving a gap", async () => {
    show(<CompanyBusiness ticker="EX" />, {});
    expect(await screen.findByText(/No annual report could be loaded/)).toBeInTheDocument();
  });

  it("names the segments when there is no annual report", async () => {
    show(<CompanyBusiness ticker="EX" />, { segments: ["Developed Markets", "Greater China"] });
    expect(await screen.findByText("Greater China")).toBeInTheDocument();
    expect(screen.getByText(/does not give each one's share of sales/)).toBeInTheDocument();
  });
});

describe("BusinessQuality", () => {
  const saved = {
    symbol: "VTRS", name: "Viatris", screened_at: "2026-12-26T23:00:00Z", screened_on: "2026-12-26", model: "m",
    path: "cyclical", path_reason: "", verdict: "PASS", verdict_reason: "Durability is low.", durability: 2,
    quality_passed: 4, quality_counted: 7, preliminary: false, peak_risk: false, capital_cycle_weight: "medium",
    durability_rows: [{ name: "Scale", score: 0.5, reason: "Many rivals.", quote: "operates in 165 countries", source: 0 }],
    quality_rows: [{ name: "Returns on capital", result: "fail", reason: "2.1%", computed: true, context_only: false, quote: "", source: null }],
    repricing_rows: [], questions: ["When is the plant reopened?"], gaps: [],
    sources: [{ title: "Annual report", url: "https://www.sec.gov/x" }],
  };

  it("explains the verdict and shows the source of a score", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(saved))));
    render(<QueryClientProvider client={new QueryClient()}><BusinessQuality ticker="VTRS" /></QueryClientProvider>);
    expect(await screen.findByText("Skip")).toBeInTheDocument();
    expect(screen.getByText("4 of 7")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: /Show every score/ }));
    expect(screen.getByRole("link", { name: "Annual report" })).toHaveAttribute("href", "https://www.sec.gov/x");
    expect(screen.getByText("Weak")).toBeInTheDocument();
    vi.unstubAllGlobals();
  });
});
