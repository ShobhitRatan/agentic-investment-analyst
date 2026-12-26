"""Company profile: annual report parsing, name matching, dates, and the endpoint (offline)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from app.data import annual_report as ar
from app.data import company
from app.data.description import founded_in, segments_in
from app.data.yahoo import company_facts_from_info
from app.schemas.company import AnnualReport, CompanyFacts


def test_facts_from_provider_info() -> None:
    facts = company_facts_from_info(
        "TCS.NS",
        {
            "longName": "Tata Consultancy Services Limited",
            "quoteType": "EQUITY",
            "city": "Mumbai",
            "country": "India",
            "financialCurrency": "INR",
            "totalRevenue": 2.8e12,
            "website": "javascript:alert(1)",
            "companyOfficers": [
                {"name": "Mr. Someone Else", "title": "CEO of North America"},
                {"name": "Mr. K. Krithivasan B.E", "title": "CEO, MD & Director"},
            ],
        },
    )
    assert facts.headquarters == "Mumbai, India"
    assert facts.chief_executive == "K. Krithivasan"
    assert facts.revenue == 2.8e12
    assert facts.website is None  # only web addresses may become links
    assert facts.employees is None


def test_degrees_are_dropped() -> None:
    officers = [{"name": "Dr. Albert Bourla D.V.M., Ph.D.", "title": "Chairman & CEO"}]
    assert company_facts_from_info("X", {"companyOfficers": officers}).chief_executive == "Albert Bourla"


def test_middle_initials_are_not_degrees() -> None:
    officers = [{"name": "Ms. Jane M. Adams", "title": "Chief Executive Officer"}]
    assert company_facts_from_info("X", {"companyOfficers": officers}).chief_executive == "Jane M. Adams"


@pytest.mark.parametrize(
    ("value", "precision", "expected"),
    [
        ("1976-04-01T00:00:00Z", 11, "April 1, 1976"),
        ("1985-07-01T00:00:00Z", 10, "July 1985"),
        ("1968-01-01T00:00:00Z", 9, "1968"),
        ("1900-01-01T00:00:00Z", 7, None),
    ],
)
def test_founding_date_is_only_as_precise_as_the_source(
    value: str, precision: int, expected: str | None
) -> None:
    assert company._written(value, precision) == expected


def test_same_ticker_on_another_exchange_is_not_the_same_company() -> None:
    assert company._same_company("The Coca-Cola Company", "Coca-Cola")
    assert not company._same_company("Target Corporation", "Tata Steel")


def test_labels_are_readable() -> None:
    assert ar._name("US", {}) == "United States"
    assert ar._name("DataCenterMember", {}) == "Data Center"
    assert ar._name("XMember", {"XMember": "Embedded Segment [Member]"}) == "Embedded"
    assert ar._name("IPhoneMember", {"IPhoneMember": "iPhone"}) == "iPhone"
    assert ar._name("NonUsMember", {"NonUsMember": "Non-US"}) == "Outside the United States"


async def test_profile_survives_missing_sources(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from app.data.service import MarketDataService
    from tests.agent_helpers import make_settings

    monkeypatch.setattr(company, "latest_annual_report", lambda *_: None)
    service = MarketDataService(make_settings(tmp_path))

    async def broken(*_: object) -> None:
        raise RuntimeError("provider down")

    monkeypatch.setattr(service, "get_company_facts", broken)
    profile = await company.build_profile("AAPL", service)
    assert profile.symbol == "AAPL"
    assert profile.facts is None and profile.founded is None and profile.annual_report is None


def _instance(facts: list[tuple[str, dict[str, str], float]]) -> bytes:
    """A small XBRL instance: (concept, {axis: member}, value), all for calendar 2025."""
    contexts, values = [], []
    for i, (concept, dims, value) in enumerate(facts):
        members = "".join(
            f'<xbrldi:explicitMember dimension="t:{axis}">t:{member}</xbrldi:explicitMember>'
            for axis, member in dims.items()
        )
        segment = f"<segment>{members}</segment>" if members else ""
        contexts.append(
            f'<context id="c{i}"><entity><identifier scheme="x">1</identifier>{segment}</entity>'
            "<period><startDate>2025-01-01</startDate><endDate>2025-12-31</endDate></period></context>"
        )
        values.append(f'<t:{concept} contextRef="c{i}" unitRef="usd">{value}</t:{concept}>')
    return (
        '<xbrl xmlns="http://www.xbrl.org/2003/instance" xmlns:xbrldi="http://xbrl.org/2006/xbrldi" '
        'xmlns:t="http://test">'
        "<t:DocumentPeriodEndDate>2025-12-31</t:DocumentPeriodEndDate>"
        + "".join(contexts)
        + '<unit id="usd"><measure>iso4217:USD</measure></unit>'
        + "".join(values)
        + "</xbrl>"
    ).encode()


def _parse(facts: list[tuple[str, dict[str, str], float]]) -> AnnualReport:
    report = ar.parse_report(_instance(facts), None, form="10-K", filed=date(2026, 2, 1), url="https://x")
    assert report is not None
    return report


def test_subtotals_are_not_counted_twice() -> None:
    axis = "ProductOrServiceAxis"
    report = _parse(
        [
            ("Revenues", {}, 1000.0),
            ("Revenues", {axis: "DevicesMember"}, 700.0),  # phones + laptops
            ("Revenues", {axis: "PhonesMember"}, 450.0),
            ("Revenues", {axis: "LaptopsMember"}, 250.0),
            ("Revenues", {axis: "CloudMember"}, 300.0),
        ]
    )
    assert sum(line.share for line in report.business_lines) == pytest.approx(1.0)
    names = {line.name for line in report.business_lines}
    assert names in ({"Phones", "Laptops", "Cloud"}, {"Devices", "Cloud"})


def test_a_split_that_does_not_add_up_is_left_out() -> None:
    axis = "StatementGeographicalAxis"
    report = _parse(
        [
            ("Revenues", {}, 1000.0),
            ("Revenues", {axis: "EuropeMember"}, 300.0),
            ("Revenues", {axis: "AsiaMember"}, 200.0),
        ]
    )
    assert report.regions == []


def test_customers_are_shares_of_sales_only() -> None:
    def concentration(customer: str, benchmark: str) -> dict[str, str]:
        return {"MajorCustomersAxis": customer, "ConcentrationRiskByBenchmarkAxis": benchmark}

    tag = "ConcentrationRiskPercentage1"
    sales = "SalesRevenueNetMember"
    report = _parse(
        [
            ("Revenues", {}, 1000.0),
            (tag, concentration("BigBuyerMember", sales), 0.25),
            (tag, concentration("CustomerBMember", sales), 0.11),
            (tag, concentration("SlowPayerMember", "AccountsReceivableMember"), 0.4),
        ]
    )
    assert [(c.name, c.named, c.share_high) for c in report.customers] == [
        ("Big Buyer", True, 0.25),
        ("Customer B", False, 0.11),
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Viatris Inc. was founded in 1961 and is headquartered in Canonsburg.", "1961"),
        ("Sells drugs. The company was founded in July 1981 and is based in Pune.", "July 1981"),
        ("Viatris Inc. was incorporated in 1902 and is based in Ohio.", "1902 (incorporated)"),
        ("Its subsidiary Mylan was founded in 1961.", None),
        ("Viatris Inc. sells drugs.", None),
        (None, None),
    ],
)
def test_founding_year_from_the_description(text: str | None, expected: str | None) -> None:
    assert founded_in(text, "Viatris Inc.") == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("It operates in four segments: Developed Markets, Greater China, JANZ, and Emerging Markets. It is.",
         ["Developed Markets", "Greater China", "JANZ", "Emerging Markets"]),
        ("It operates through three segments: Refining & Marketing; Midstream; and Renewable Diesel.",
         ["Refining & Marketing", "Midstream", "Renewable Diesel"]),
        ("It operates in three segments: Data Center, Client and Gaming, and Embedded.",
         ["Data Center", "Client and Gaming", "Embedded"]),
        ("It operates through Steel Products and Others segments.", ["Steel Products", "Others"]),
        ("It operates in three segments, Retail and Wholesale.", []),  # the count does not agree
        ("The Retail segment sells food.", []),
        (None, []),
    ],
)  # fmt: skip
def test_segment_names_from_the_description(text: str | None, expected: list[str]) -> None:
    assert segments_in(text) == expected


async def test_the_description_fills_in_for_missing_sources(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from app.data.service import MarketDataService
    from tests.agent_helpers import make_settings

    text = "It operates in two segments, Insurance and CenterWell. Humana Inc. was founded in 1961."
    facts = CompanyFacts(symbol="HUM", name="Humana Inc.", quote_type="EQUITY", description=text, source="x")
    service = MarketDataService(make_settings(tmp_path))

    async def known(*_: object) -> CompanyFacts:
        return facts

    monkeypatch.setattr(service, "get_company_facts", known)
    monkeypatch.setattr(company, "latest_annual_report", lambda *_: None)
    monkeypatch.setattr(company, "founding_date", lambda *_: None)
    profile = await company.build_profile("HUM", service)
    assert (profile.founded, profile.founded_source) == ("1961", "Yahoo Finance")
    assert profile.segments == ["Insurance", "CenterWell"]
    monkeypatch.setattr(company, "founding_date", lambda *_: "May 1, 1961")
    assert (await company.build_profile("HUM", service)).founded_source == "Wikidata"
