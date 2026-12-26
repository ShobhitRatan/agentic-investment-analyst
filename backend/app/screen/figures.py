"""Yearly figures and the checks that follow from them. No model is involved here.

The screen says what each check is about; where it gives no number, the limit used is a constant below.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from app.schemas.company import AnnualReport
from app.schemas.screen import QualityRow, Result

# Limits the screen leaves open.
NET_DEBT_TO_EBITDA = (2.5, 4.0)  # pass up to, partial up to; EBITDA averaged over the years
RETURN_ON_CAPITAL = (0.10, 0.06)  # pass from, partial from; averaged over the years
RETURN_ON_EQUITY = (0.12, 0.08)  # lenders and insurers
EQUITY_TO_ASSETS = (0.08, 0.05)  # lenders and insurers
SHARES_SOLD = (0.02, 0.10)  # new shares sold over all years, as a share of today's market value
PEAK_MARGIN = 1.25  # latest operating margin against its average
MIN_YEARS = 3
_LENDER = re.compile(r"bank|insurance|credit services|mortgage", re.IGNORECASE)


@dataclass(frozen=True)
class Year:
    end: str
    revenue: float | None = None
    gross_profit: float | None = None
    operating_income: float | None = None
    ebitda: float | None = None
    net_income: float | None = None
    operating_cash: float | None = None
    free_cash: float | None = None
    capex: float | None = None
    shares_sold: float | None = None
    net_debt: float | None = None
    equity: float | None = None
    assets: float | None = None
    invested_capital: float | None = None
    retained_earnings: float | None = None
    tax_rate: float | None = None


@dataclass(frozen=True)
class Figures:
    industry: str
    currency: str  # of the yearly figures
    years: list[Year] = field(default_factory=list)  # oldest first
    market_value: float | None = None  # in `currency`

    @property
    def lender(self) -> bool:
        return bool(_LENDER.search(self.industry))

    def series(self, name: str) -> list[float]:
        return [v for y in self.years if (v := getattr(y, name)) is not None]


_ROWS = {
    "revenue": ("income", "Total Revenue"),
    "gross_profit": ("income", "Gross Profit"),
    "operating_income": ("income", "Operating Income"),
    "ebitda": ("income", "Normalized EBITDA"),
    "net_income": ("income", "Net Income"),
    "tax_rate": ("income", "Tax Rate For Calcs"),
    "operating_cash": ("cash", "Operating Cash Flow"),
    "free_cash": ("cash", "Free Cash Flow"),
    "capex": ("cash", "Capital Expenditure"),
    "shares_sold": ("cash", "Issuance Of Capital Stock"),
    "net_debt": ("balance", "Net Debt"),
    "equity": ("balance", "Stockholders Equity"),
    "assets": ("balance", "Total Assets"),
    "invested_capital": ("balance", "Invested Capital"),
    "retained_earnings": ("balance", "Retained Earnings"),
}


def read_years(income: pd.DataFrame, balance: pd.DataFrame, cash: pd.DataFrame) -> list[Year]:
    """Statements as the provider sends them: one column per year, newest first."""
    tables = {"income": income, "balance": balance, "cash": cash}

    def value(table: str, row: str, end: Any) -> float | None:
        frame = tables[table]
        if row not in frame.index or end not in frame.columns:
            return None
        found = frame.loc[row, end]
        return None if pd.isna(found) else float(found)

    years = []
    for end in sorted(income.columns):
        found = {name: value(table, row, end) for name, (table, row) in _ROWS.items()}
        if found["revenue"] is None:
            continue
        if found["net_debt"] is None:  # the provider leaves the row out when cash is larger than debt
            debt = value("balance", "Total Debt", end)
            held = value("balance", "Cash Cash Equivalents And Short Term Investments", end)
            if held is None:
                held = value("balance", "Cash And Cash Equivalents", end)
            found["net_debt"] = (debt or 0.0) - held if held is not None else None
        years.append(Year(end=str(pd.Timestamp(str(end)).date()), **found))
    return years


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _row(name: str, result: Result, reason: str, context_only: bool = False) -> QualityRow:
    return QualityRow(name=name, result=result, reason=reason, computed=True, context_only=context_only)


def _at_least(value: float, limits: tuple[float, float]) -> Result:
    return "pass" if value >= limits[0] else "partial" if value >= limits[1] else "fail"


def _at_most(value: float, limits: tuple[float, float]) -> Result:
    return "pass" if value <= limits[0] else "partial" if value <= limits[1] else "fail"


def margins(f: Figures, name: str) -> list[float]:
    return [v / y.revenue for y in f.years if (v := getattr(y, name)) is not None and y.revenue]


def growth(f: Figures) -> list[float]:
    r = f.series("revenue")
    return [b / a - 1 for a, b in zip(r, r[1:], strict=False) if a > 0]


def returns_on_capital(f: Figures) -> list[float]:
    return [
        y.operating_income * (1 - (y.tax_rate if y.tax_rate is not None else 0.25)) / y.invested_capital
        for y in f.years
        if y.operating_income is not None and y.invested_capital and y.invested_capital > 0
    ]


def peak_risk(f: Figures) -> bool:
    m = margins(f, "operating_income")
    return len(m) >= MIN_YEARS and _mean(m) > 0 and m[-1] > PEAK_MARGIN * _mean(m)


def cyclical_checks(f: Figures) -> list[QualityRow]:
    """The checks of the cyclical path that follow from the figures. The model judges the others."""
    rows = [_free_cash(f), _balance_sheet(f), _capital_returns(f), _dilution(f)]
    m = margins(f, "operating_income")
    earned = f.series("ebitda")
    name = "Valuation context"
    if f.lender or f.market_value is None or not earned or _mean(earned) <= 0 or not f.series("net_debt"):
        rows.append(_row(name, "unknown", "No enterprise value to EBITDA for this company.", True))
    else:
        multiple = (f.market_value + f.series("net_debt")[-1]) / _mean(earned)
        note = f"Enterprise value is {multiple:.1f} times average EBITDA of the past {len(earned)} years."
        if peak_risk(f):
            note += f" The operating margin of {_pct(m[-1])} is far above its average of {_pct(_mean(m))}."
        rows.append(_row(name, _at_most(multiple, (12.0, 18.0)), note, True))
    return rows


def _free_cash(f: Figures) -> QualityRow:
    name = "Through-cycle FCF"
    if f.lender:
        earned = f.series("net_income")
        if len(earned) < MIN_YEARS:
            return _row(name, "unknown", "Fewer than three years of profit figures.")
        good = sum(v > 0 for v in earned)
        result: Result = "pass" if good == len(earned) else "partial" if sum(earned) > 0 else "fail"
        return _row(name, result, f"Profitable in {good} of {len(earned)} years. Profit is used for lenders.")
    cash = f.series("free_cash")
    if len(cash) < MIN_YEARS:
        return _row(name, "unknown", "Fewer than three years of cash flow figures.")
    good = sum(v > 0 for v in cash)
    result = "fail" if sum(cash) <= 0 else "pass" if good > len(cash) / 2 else "partial"
    total = "positive" if sum(cash) > 0 else "negative"
    return _row(
        name, result, f"Positive in {good} of {len(cash)} years, and {total} over all of them together."
    )


def _balance_sheet(f: Figures) -> QualityRow:
    name = "Balance sheet"
    last = f.years[-1] if f.years else Year("")
    if f.lender:
        if last.equity is None or not last.assets:
            return _row(name, "unknown", "No equity or assets figure.")
        ratio = last.equity / last.assets
        return _row(name, _at_least(ratio, EQUITY_TO_ASSETS), f"Equity is {_pct(ratio)} of assets.")
    if last.net_debt is None:
        return _row(name, "unknown", "No debt or cash figure for the latest year.")
    if last.net_debt <= 0:
        return _row(name, "pass", "More cash than debt.")
    earned = f.series("ebitda")
    if len(earned) < MIN_YEARS:
        return _row(name, "unknown", "Fewer than three years of EBITDA to compare the debt with.")
    if _mean(earned) <= 0:
        return _row(name, "fail", "Has net debt, and average EBITDA is negative.")
    ratio = last.net_debt / _mean(earned)
    note = f"Net debt is {ratio:.1f} times average EBITDA of the past {len(earned)} years."
    return _row(name, _at_most(ratio, NET_DEBT_TO_EBITDA), note)


def _capital_returns(f: Figures) -> QualityRow:
    name = "Returns on capital"
    if f.lender:
        earned = [y.net_income / y.equity for y in f.years if y.net_income is not None and y.equity]
        if len(earned) < MIN_YEARS:
            return _row(name, "unknown", "Fewer than three years of return on equity.")
        note = f"Return on equity averaged {_pct(_mean(earned))} over {len(earned)} years."
        return _row(name, _at_least(_mean(earned), RETURN_ON_EQUITY), note)
    r = returns_on_capital(f)
    if len(r) < MIN_YEARS:
        return _row(name, "unknown", "Fewer than three years of return on capital.")
    result = _at_least(_mean(r), RETURN_ON_CAPITAL)
    note = f"Return on invested capital averaged {_pct(_mean(r))} over {len(r)} years, latest {_pct(r[-1])}."
    if result == "fail" and r[-1] >= RETURN_ON_CAPITAL[1]:
        result, note = "partial", note + " Improving."
    return _row(name, result, note)


def _dilution(f: Figures) -> QualityRow:
    name = "Dilution / claims"
    if len(f.years) < MIN_YEARS or not f.series("operating_cash") or not f.market_value:
        return _row(name, "unknown", "No figures for new shares sold.")
    sold = sum(f.series("shares_sold")) / f.market_value
    note = f"New shares sold over {len(f.years)} years equal {_pct(sold)} of today's market value."
    return _row(name, _at_most(sold, SHARES_SOLD), note)


def tech_checks(f: Figures, report: AnnualReport | None) -> list[QualityRow]:
    """The Lead Edge checks that follow from the figures. Recurring revenue is left to the model."""
    revenue, grew, gross = f.series("revenue"), growth(f), margins(f, "gross_profit")
    rate = {"INR": 0.01}.get(f.currency, 1.0)  # rounded down: only decides if sales top $10 million
    if not revenue:
        size = _row("Revenue Scale", "unknown", "No revenue figure.")
    else:
        big: Result = "pass" if revenue[-1] * rate >= 10e6 else "fail"
        size = _row("Revenue Scale", big, f"{revenue[-1] / 1e6:,.0f} million {f.currency} last year.")
    if not grew:
        faster = _row("Growth Rate", "unknown", "No growth figure.")
    else:
        result = _at_least(grew[-1], (0.25, 0.15))
        note = f"Revenue grew {_pct(grew[-1])} last year."
        if result == "pass" and len(grew) > 1 and grew[-2] - grew[-1] > 0.15:
            result, note = "partial", note + f" It slowed from {_pct(grew[-2])}."
        faster = _row("Growth Rate", result, note)
    if not gross:
        kept = _row("Gross Margins", "unknown", "No gross margin figure.")
    else:
        kept = _row("Gross Margins", _at_least(gross[-1], (0.70, 0.60)), f"{_pct(gross[-1])}.")
    return [size, faster, kept, _efficiency(f), _profitable(f), _concentration(report), _price(f)]


def _efficiency(f: Figures) -> QualityRow:
    name = "Capital Efficiency"
    cash, kept, revenue = f.series("free_cash"), f.series("retained_earnings"), f.series("revenue")
    if cash and sum(cash) > 0:
        return _row(name, "pass", f"Brought in more cash than it spent over the past {len(cash)} years.")
    if not kept or not revenue:
        return _row(name, "unknown", "No figure for the money used so far.")
    if kept[-1] >= 0:
        return _row(name, "pass", "Profits since its start are larger than losses.")
    ratio = revenue[-1] / -kept[-1]
    note = f"Yearly revenue is {ratio:.2f} times all losses since its start, used in place of cash spent."
    return _row(name, _at_least(ratio, (1.0, 0.5)), note)


def _profitable(f: Figures) -> QualityRow:
    earned, cash = f.series("net_income"), f.series("operating_cash")
    if not earned and not cash:
        return _row("Profitability", "unknown", "No profit figure.")
    if earned and earned[-1] > 0:
        return _row("Profitability", "pass", "Made a net profit last year.")
    if cash and cash[-1] > 0:
        return _row("Profitability", "pass", "Net loss last year, but its operations brought in cash.")
    return _row("Profitability", "fail", "Net loss last year, and its operations used cash.")


def _concentration(report: AnnualReport | None) -> QualityRow:
    name = "Customer Concentration"
    if report is None:
        return _row(name, "unknown", "No annual report data on large customers.")
    if not report.customers:
        note = "No customer's share of sales in the annual report's data. 10% or more must be reported."
        return _row(name, "pass", note)
    top = report.customers[0]
    note = f"The largest reported customer is {_pct(top.share_high)} of sales."
    return _row(name, _at_most(top.share_high, (0.15, 0.25)), note)


def _price(f: Figures) -> QualityRow:
    """Value in 21 months at today's growth and a cautious sales multiple, against today's price."""
    name = "Reasonable Valuation"
    revenue, grew, gross, debt = (
        f.series("revenue"), growth(f), margins(f, "gross_profit"), f.series("net_debt"),
    )  # fmt: skip
    if not (revenue and grew and gross and debt and f.market_value):
        return _row(name, "unknown", "Not enough figures to work out a future value.")
    price = f.market_value + debt[-1]
    if price <= 0:
        return _row(name, "pass", "The market value is smaller than its net cash.")
    multiple = 5.0 if gross[-1] < 0.70 else 10.0 if grew[-1] >= 0.15 else 8.0
    ahead = revenue[-1] * (1 + grew[-1]) ** 1.75 * multiple / price - 1
    note = (
        f"Costs {price / revenue[-1]:.1f} times sales. At the same growth for 21 months and {multiple:.0f} "
        f"times sales, its value would be {abs(ahead) * 100:.0f}% {'more' if ahead >= 0 else 'less'}."
    )
    return _row(name, _at_least(ahead, (0.30, 0.0)), note)
