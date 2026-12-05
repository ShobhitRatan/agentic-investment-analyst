"""No feature may use future data.

For each market, features computed on the full history must equal features computed on
history truncated at date t, for every date <= t. Any rolling window that is centered,
back-filled, or normalized with full-sample statistics fails this test.
"""

from collections.abc import Callable

import pandas as pd
import pytest

from app.features.indicators import add_indicators
from app.features.market import add_market_features
from app.features.service import build_features
from app.features.volatility import add_volatility_features

from .conftest import cleaned_fixture

MARKETS = {
    "US": ("AAPL", "^GSPC", "^VIX"),
    "IN": ("RELIANCE.NS", "^NSEI", "^INDIAVIX"),
}
# The early cut lands inside warm-up windows, which catches back-filled warm-up values.
CUTS = (10, 80, 160, 230)

Builder = Callable[[pd.DataFrame, pd.Series, pd.Series], pd.DataFrame]
BUILDERS: dict[str, Builder] = {
    "indicators": lambda df, b, v: add_indicators(df),
    "volatility": lambda df, b, v: add_volatility_features(df),
    "market": lambda df, b, v: add_market_features(df, b, v),
    "pipeline": build_features,
}


@pytest.mark.parametrize("market", MARKETS)
@pytest.mark.parametrize("builder", BUILDERS)
def test_no_lookahead(market: str, builder: str) -> None:
    asset_sym, bench_sym, vix_sym = MARKETS[market]
    prices = cleaned_fixture(asset_sym)
    bench = cleaned_fixture(bench_sym)["close"]
    vix = cleaned_fixture(vix_sym)["close"]
    build = BUILDERS[builder]

    full = build(prices, bench, vix)
    for cut in CUTS:
        t = prices.index[cut - 1]
        partial = build(prices.iloc[:cut], bench[bench.index <= t], vix[vix.index <= t])
        pd.testing.assert_frame_equal(
            full.iloc[:cut], partial, check_exact=False, rtol=1e-9, check_freq=False
        )
