"""Who a company is: identity, headline figures, and how its latest annual report splits sales."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field


class CompanyFacts(BaseModel):
    """Identity and headline figures from the market data provider. Ratios are decimals."""

    symbol: str
    name: str | None = None
    quote_type: str | None = None
    description: str | None = None
    sector: str | None = None
    industry: str | None = None
    headquarters: str | None = None
    website: str | None = None
    employees: int | None = None
    chief_executive: str | None = None
    currency: str | None = None  # currency of the figures below, which can differ from the price
    revenue: float | None = None  # past 12 months
    net_income: float | None = None
    ebitda: float | None = None
    gross_margin: float | None = None
    operating_margin: float | None = None
    total_cash: float | None = None
    total_debt: float | None = None
    year_high: float | None = None
    year_low: float | None = None
    source: str = ""


class RevenueSlice(BaseModel):
    name: str
    value: float
    share: float  # of total revenue


class MajorCustomer(BaseModel):
    name: str
    named: bool  # False when the report only says "Customer A"
    share_low: float
    share_high: float


class AnnualReport(BaseModel):
    form: str
    filed: date
    period_end: date
    url: str
    currency: str | None = None
    revenue: float | None = None
    business_lines: list[RevenueSlice] = Field(default_factory=list)
    business_basis: str | None = None  # "products" or "segments"
    regions: list[RevenueSlice] = Field(default_factory=list)
    customers: list[MajorCustomer] = Field(default_factory=list)


class CompanyProfile(BaseModel):
    symbol: str
    facts: CompanyFacts | None = None
    founded: str | None = None  # "1976" or "April 1, 1976", as precise as the source
    founded_source: str | None = None
    segments: list[str] = []  # names only, from the description, when the annual report gives no split
    annual_report: AnnualReport | None = None
