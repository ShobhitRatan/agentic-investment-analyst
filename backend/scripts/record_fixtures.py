"""Record real Yahoo Finance responses as test fixtures (run manually; tests never hit the network).

    python scripts/record_fixtures.py
"""

from __future__ import annotations

from pathlib import Path

from app.data.yahoo import YahooProvider

FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
SYMBOLS = ["AAPL", "^GSPC", "^VIX", "RELIANCE.NS", "TCS.BO", "^NSEI", "^INDIAVIX"]


def fixture_name(symbol: str) -> str:
    return symbol.replace("^", "IDX_").replace(".", "_") + "__1y_1d.csv"


def main() -> None:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    provider = YahooProvider(max_concurrency=1)
    for symbol in SYMBOLS:
        df = provider.get_history(symbol, "1y", "1d")
        path = FIXTURES / fixture_name(symbol)
        df.to_csv(path)
        print(f"{symbol}: {len(df)} rows -> {path.name}")


if __name__ == "__main__":
    main()
