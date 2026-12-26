import json
from pathlib import Path

from app.data.filings import us_company_title


def test_company_title_comes_from_the_cached_sec_list(tmp_path: Path) -> None:
    (tmp_path / "sec_company_tickers.json").write_text(
        json.dumps({"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."}}),
        encoding="utf-8",
    )
    assert us_company_title("AAPL", tmp_path) == "Apple Inc."
    assert us_company_title("MSFT", tmp_path) is None
