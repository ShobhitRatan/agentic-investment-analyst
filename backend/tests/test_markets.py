import pytest

from app.data.markets import PROFILES, InvalidTickerError, MarketCode, resolve_ticker


@pytest.mark.parametrize(
    ("raw", "market", "symbol", "exp_market", "exchange"),
    [
        ("aapl", None, "AAPL", MarketCode.US, "US"),
        (" BRK-B ", None, "BRK-B", MarketCode.US, "US"),
        ("RELIANCE.NS", None, "RELIANCE.NS", MarketCode.IN, "NSE"),
        ("tcs.bo", None, "TCS.BO", MarketCode.IN, "BSE"),
        ("M&M.NS", None, "M&M.NS", MarketCode.IN, "NSE"),
        ("BAJAJ-AUTO.NS", None, "BAJAJ-AUTO.NS", MarketCode.IN, "NSE"),
        ("TCS", MarketCode.IN, "TCS.NS", MarketCode.IN, "NSE"),
        ("^NSEI", None, "^NSEI", MarketCode.IN, "INDEX"),
        ("^INDIAVIX", None, "^INDIAVIX", MarketCode.IN, "INDEX"),
        ("^GSPC", None, "^GSPC", MarketCode.US, "INDEX"),
        ("^VIX", None, "^VIX", MarketCode.US, "INDEX"),
    ],
)
def test_resolve(
    raw: str, market: MarketCode | None, symbol: str, exp_market: MarketCode, exchange: str
) -> None:
    t = resolve_ticker(raw, market)
    assert (t.symbol, t.market, t.exchange) == (symbol, exp_market, exchange)


@pytest.mark.parametrize("raw", ["", "AAPL; DROP", "../etc", "A" * 25, "RELIANCE.XX", "USDINR=X"])
def test_rejects_bad_tickers(raw: str) -> None:
    with pytest.raises(InvalidTickerError):
        resolve_ticker(raw)


def test_rejects_market_conflict() -> None:
    with pytest.raises(InvalidTickerError):
        resolve_ticker("RELIANCE.NS", MarketCode.US)
    with pytest.raises(InvalidTickerError):
        resolve_ticker("^NSEI", MarketCode.US)


def test_profiles_are_market_specific() -> None:
    us, india = PROFILES[MarketCode.US], PROFILES[MarketCode.IN]
    assert (us.currency, us.calendar, us.benchmark, us.volatility_index) == ("USD", "NYSE", "^GSPC", "^VIX")
    assert (india.currency, india.calendar, india.benchmark, india.volatility_index) == (
        "INR", "NSE", "^NSEI", "^INDIAVIX",
    )
    assert india.round_trip_cost_bps > us.round_trip_cost_bps
