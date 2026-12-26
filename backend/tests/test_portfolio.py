import numpy as np
import pandas as pd

from app.data.markets import PROFILES, MarketCode
from app.portfolio.suggest import RULES, build_portfolio, momentum_and_vol, select_symbols


def _closes() -> pd.DataFrame:
    index = pd.bdate_range("2022-01-03", periods=320)
    data = {}
    # Stronger trends get higher 12-1 momentum. Two names share a sector so the cap can bind.
    specs = {
        "AAA": (100, 0.004, "Tech"),
        "BBB": (100, 0.003, "Tech"),
        "CCC": (100, 0.0025, "Tech"),
        "DDD": (100, 0.0015, "Health"),
        "EEE": (100, 0.001, "Energy"),
        "FFF": (80, 0.0004, "Staples"),
        "GGG": (70, 0.0003, "Staples"),
        "HHH": (60, 0.0002, "Utilities"),
        "III": (50, 0.0001, "Utilities"),
        "JJJ": (40, 0.00005, "Real Estate"),
        "KKK": (30, 0.00001, "Real Estate"),
        "ZZZ": (20, -0.0002, "Materials"),
    }
    for i, (symbol, (start, drift, _sector)) in enumerate(specs.items()):
        noise = np.sin(np.arange(len(index)) / (7 + i)) * 0.01
        rets = drift + noise
        data[symbol] = start * np.cumprod(1 + rets)
    return pd.DataFrame(data, index=index)


def test_momentum_skips_the_latest_month() -> None:
    closes = _closes()
    momentum, vol = momentum_and_vol(closes)
    expected = closes["AAA"].iloc[-22] / closes["AAA"].iloc[-253] - 1
    assert momentum["AAA"] == expected
    assert vol["AAA"] > 0


def test_sector_cap_skips_the_extra_tech_name() -> None:
    ranked = ["AAA", "BBB", "CCC", "DDD", "EEE"]
    sectors = {"AAA": "Tech", "BBB": "Tech", "CCC": "Tech", "DDD": "Health", "EEE": "Energy"}
    chosen = select_symbols(ranked, sectors, RULES["aggressive"], set())
    assert chosen == ["AAA", "BBB", "CCC", "DDD", "EEE"]
    capped = select_symbols(ranked, sectors, RULES["moderate"].__class__("moderate", 4, 2, 0.1, 0.15), set())
    assert capped == ["AAA", "BBB", "DDD", "EEE"]


def test_removed_stock_is_replaced_and_added_stock_is_kept() -> None:
    closes = _closes()
    sectors = {
        "AAA": "Tech",
        "BBB": "Tech",
        "CCC": "Tech",
        "DDD": "Health",
        "EEE": "Energy",
        "FFF": "Staples",
        "GGG": "Staples",
        "HHH": "Utilities",
        "III": "Utilities",
        "JJJ": "Real Estate",
        "KKK": "Real Estate",
        "ZZZ": "Materials",
    }
    names = {symbol: symbol for symbol in closes.columns}
    benchmark = closes["FFF"]
    base = build_portfolio(closes, benchmark, sectors, names, {"AAA": 2}, PROFILES[MarketCode.US], "aggressive", [], [])
    symbols = [row["symbol"] for row in base["holdings"]]
    assert "AAA" in symbols
    assert next(row["funds"] for row in base["holdings"] if row["symbol"] == "AAA") == 2
    removed = build_portfolio(closes, benchmark, sectors, names, None, PROFILES[MarketCode.US], "aggressive", [], ["AAA"])
    assert "AAA" not in [row["symbol"] for row in removed["holdings"]]
    added = build_portfolio(closes, benchmark, sectors, names, None, PROFILES[MarketCode.US], "aggressive", ["ZZZ"], [])
    assert any(row["symbol"] == "ZZZ" and row["added"] for row in added["holdings"])
    assert added["cash"] >= 0
    assert abs(sum(row["weight"] for row in added["holdings"]) + added["cash"] - 1) < 1e-6
