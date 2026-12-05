"""Recent IPOs (short history) and company-name search."""

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.graph import build_graph
from app.agents.llm import LLM
from app.data.markets import MarketCode
from app.data.service import MarketDataService
from app.data.yahoo import search_result
from app.main import create_app
from app.schemas.analysis import AnalysisReport
from app.schemas.fundamentals import SearchResult

from .agent_helpers import RichFixtureProvider, make_deps, make_settings
from .conftest import make_ohlcv

IPO_SESSIONS = 12


class IpoProvider(RichFixtureProvider):
    """Recorded fixtures plus NEWCO, a stock that listed 12 sessions ago."""

    def get_history(self, symbol: str, period: Any, interval: Any) -> pd.DataFrame:
        if symbol == "NEWCO":
            dates = pd.bdate_range("2026-10-01", periods=IPO_SESSIONS)
            closes = [100 * (1.03 if i % 2 else 0.98) ** (i // 2 + 1) for i in range(IPO_SESSIONS)]
            return make_ohlcv(dates, closes, "America/New_York")
        return super().get_history(symbol, period, interval)

    def search(self, query: str, limit: int) -> list[SearchResult]:
        rows = [
            SearchResult(
                symbol="TCS.BO",
                name="TATA CONSULTANCY SERVICES LTD.",
                exchange="BSE",
                market="IN",
                quote_type="EQUITY",
            ),
            SearchResult(
                symbol="TCS.NS",
                name="TATA CONSULTANCY SERV LT",
                exchange="NSE",
                market="IN",
                quote_type="EQUITY",
            ),
            SearchResult(
                symbol="TCS", name="TCS Group (US)", exchange="NASDAQ", market="US", quote_type="EQUITY"
            ),
        ]
        return rows[:limit]


def ipo_deps(tmp_path: Path) -> Any:
    deps = make_deps(tmp_path)
    provider = IpoProvider()
    deps.market_data.providers = {MarketCode.US: provider, MarketCode.IN: provider}
    return deps


async def test_recent_ipo_is_analyzed_with_warnings_and_capped_confidence(tmp_path: Path) -> None:
    deps = ipo_deps(tmp_path)
    graph = build_graph(deps, InMemorySaver())
    config: Any = {"configurable": {"thread_id": "ipo"}}
    await graph.ainvoke(
        {"ticker": "NEWCO", "horizon": "3M", "risk_profile": "moderate", "revisions": 0}, config
    )
    state = (await graph.aget_state(config)).values
    assert not state.get("aborted"), state.get("aborted")  # no longer rejected for < 30 rows
    report = AnalysisReport.model_validate(state["report"])
    assert report.data.history_sessions == IPO_SESSIONS
    assert any("trading sessions of history" in w for w in report.warnings)
    # 20-day window not applicable: hv20 empty, since-listing estimate used instead (and for sizing)
    assert report.volatility and report.volatility.hv20 is None
    assert report.volatility.hv_since_listing is not None and report.volatility.hv_since_listing > 0
    assert report.risk.vol_used == pytest.approx(report.volatility.hv_since_listing)
    assert report.confidence <= 0.3
    assert report.forecast and any("ML model inputs need more history" in w for w in report.forecast.warnings)


def test_volatility_endpoint_marks_short_history(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    provider = IpoProvider()
    service = MarketDataService(settings, providers={MarketCode.US: provider, MarketCode.IN: provider})
    with TestClient(create_app(settings, service, LLM(None, "none"))) as client:
        snap = client.get("/api/market/NEWCO/volatility").json()["snapshot"]
        assert snap["short_history"] is True and snap["history_sessions"] == IPO_SESSIONS
        assert snap["hv_20"] is None and snap["hv_since_listing"] > 0
        aapl = client.get("/api/market/AAPL/volatility").json()["snapshot"]
        assert aapl["short_history"] is False and aapl["hv_since_listing"] is None


def test_search_endpoint_filters_market_and_orders_nse_first(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    provider = IpoProvider()
    service = MarketDataService(settings, providers={MarketCode.US: provider, MarketCode.IN: provider})
    with TestClient(create_app(settings, service, LLM(None, "none"))) as client:
        india = client.get("/api/market/search", params={"q": "tata consult", "market": "IN"}).json()
        assert [r["symbol"] for r in india] == ["TCS.NS", "TCS.BO"]
        both = client.get("/api/market/search", params={"q": "tcs"}).json()
        assert {r["symbol"] for r in both} == {"TCS.NS", "TCS.BO", "TCS"}
        assert client.get("/api/market/search", params={"q": ""}).status_code == 422


def test_yahoo_search_results_are_mapped_and_filtered() -> None:
    ant = search_result(
        {"symbol": "ANT", "longname": "Anthropic, PBC", "exchange": "NMS", "quoteType": "EQUITY"}
    )
    assert ant and (ant.symbol, ant.exchange, ant.market) == ("ANT", "NASDAQ", "US")
    nse = search_result(
        {
            "symbol": "ASTRAMICRO.NS",
            "shortname": "ASTRA MICROWAVE LTD",
            "exchange": "NSI",
            "quoteType": "EQUITY",
        }
    )
    assert nse and (nse.market, nse.exchange) == ("IN", "NSE")
    # futures, crypto and foreign listings are not supported markets
    assert search_result({"symbol": "SAAPL=F", "exchange": "CME", "quoteType": "FUTURE"}) is None
    assert search_result({"symbol": "RELIANCE-USD", "exchange": "CCC", "quoteType": "CRYPTOCURRENCY"}) is None
    assert search_result({"symbol": "RIGD.IL", "exchange": "IOB", "quoteType": "EQUITY"}) is None
    assert search_result({"symbol": "RLI.DU", "exchange": "DUS", "quoteType": "EQUITY"}) is None


async def test_search_returns_none_without_a_search_provider(tmp_path: Path) -> None:
    from .conftest import FixtureProvider

    settings = make_settings(tmp_path)
    plain = FixtureProvider()
    service = MarketDataService(settings, providers={MarketCode.US: plain, MarketCode.IN: plain})
    assert await service.search("apple") is None
