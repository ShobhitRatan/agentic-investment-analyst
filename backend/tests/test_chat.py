"""Ask: stock questions are matched to the right listing and answered from the app's data."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.data.markets import MarketCode
from app.data.service import MarketDataService
from app.main import create_app
from app.schemas.fundamentals import SearchResult

from .agent_helpers import RichFixtureProvider, make_settings

_TITLES = [
    ("NVDA", "NVIDIA CORP"),
    ("AAPL", "Apple Inc."),
    ("MSFT", "MICROSOFT CORP"),
    ("MCD", "MCDONALDS CORP"),
    ("GM", "General Motors Co"),
    ("TGT", "TARGET CORP"),
    ("AMD", "ADVANCED MICRO DEVICES INC"),
    ("NOW", "ServiceNow, Inc."),
    ("VKTX", "Viking Therapeutics, Inc."),
    ("IS", "Ironsource Ltd"),
]
_INDIA = [("RELIANCE.NS", "Reliance Industries Limited"), ("DIVISLAB.NS", "Divi's Laboratories Limited")]


class SearchableProvider(RichFixtureProvider):
    def search(self, query: str, limit: int) -> list[SearchResult]:
        wanted = query.lower().replace("'", "")
        return [
            SearchResult(symbol=s, name=n, exchange="NSE", market="IN", quote_type="EQUITY")
            for s, n in _INDIA
            if n.lower().replace("'", "").startswith(wanted)
        ][:limit]


def _quarter(date: str, shares: float) -> dict[str, object]:
    row = {"symbol": "AAPL", "name": "Apple", "value": 2_000_000.0, "shares": shares}
    return {"report_date": date, "filed": date, "holdings": {"AAPL": row}}


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    settings: Settings = make_settings(tmp_path)
    settings.data_dir.mkdir(parents=True)
    rows = {str(i): {"cik_str": i, "ticker": t, "title": n} for i, (t, n) in enumerate(_TITLES)}
    (settings.data_dir / "sec_company_tickers.json").write_text(json.dumps(rows), encoding="utf-8")
    provider = SearchableProvider()
    service = MarketDataService(settings, providers={MarketCode.US: provider, MarketCode.IN: provider})
    return TestClient(create_app(settings, service))


@pytest.fixture
def book(monkeypatch: pytest.MonkeyPatch) -> None:
    quarters = [_quarter("2026-09-30", 12.0), _quarter("2026-06-30", 10.0)]
    funds = [{"id": "1", "name": "Viking Global", "quarters": quarters}]
    monkeypatch.setattr("app.api.chat.peek_book", lambda _: {"report_date": "2026-09-30", "funds": funds})


def _ask(client: TestClient, question: str, market: str = "US", **extra: object) -> dict[str, object]:
    response = client.post("/api/chat", json={"question": question, "market": market, **extra})
    assert response.status_code == 200, response.text
    return dict(response.json())


def _symbols(body: dict[str, object]) -> list[str]:
    return [row["symbol"] for row in body["stocks"]]  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("question", "market", "expected"),
    [
        ("What is the price of Nvidia?", "US", ["NVDA"]),  # "is" used to be read as the ticker IS
        ("price of apple", "US", ["AAPL"]),
        ("What are Apple's margins?", "US", ["AAPL"]),
        ("McDonald's dividend", "US", ["MCD"]),
        ("how expensive is general motors", "US", ["GM"]),
        ("What is the price of Target?", "US", ["TGT"]),
        ("What is AMD's P/E?", "US", ["AMD"]),
        ("What is the P/E of NOW?", "US", ["NOW"]),
        ("compare apple and microsoft margins", "US", ["AAPL", "MSFT"]),
        ("Viking Therapeutics price", "US", ["VKTX"]),
        ("What is the price of Reliance Industries?", "IN", ["RELIANCE.NS"]),
        ("Divi's Laboratories margins", "IN", ["DIVISLAB.NS"]),
        ("how do i make money", "US", []),
        ("how is the market doing", "US", []),
    ],
)
def test_question_is_matched_to_the_stock(
    client: TestClient, book: None, question: str, market: str, expected: list[str]
) -> None:
    assert _symbols(_ask(client, question, market)) == expected


def test_general_question_covers_price_numbers_risk_funds_and_news(client: TestClient, book: None) -> None:
    body = _ask(client, "Is Apple a good buy?")
    answer = str(body["answer"])
    for part in ("**Price:**", "**Valuation:**", "**Business:**", "**Possible", "**Funds:**", "headlines:**"):
        assert part in answer, part
    assert "profit margin 20.0%" in answer
    assert "bought more (+20%)" in answer
    assert "can't tell you whether to buy or sell" in answer


def test_specific_question_stays_on_topic(client: TestClient, book: None) -> None:
    answer = str(_ask(client, "What is the P/E of Apple?")["answer"])
    assert "28.0 times" in answer
    assert "**Funds:**" not in answer and "headlines" not in answer


def test_fund_and_stock_together(client: TestClient, book: None) -> None:
    assert "bought more (+20%)" in str(_ask(client, "Does Viking hold Apple?")["answer"])
    assert "not in its latest 13F report" in str(_ask(client, "Does Viking hold Nvidia?")["answer"])


def test_follow_up_uses_the_last_stock(client: TestClient, book: None) -> None:
    history = [{"role": "user", "text": "Tell me about Apple"}]
    assert _symbols(_ask(client, "What about its debt?", history=history)) == ["AAPL"]


def test_unknown_company_is_named_in_the_reply(client: TestClient, book: None) -> None:
    body = _ask(client, "Should I invest in Zorblax?")
    assert "Zorblax" in str(body["answer"]) and _symbols(body) == []
