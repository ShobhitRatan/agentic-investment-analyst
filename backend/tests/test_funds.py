from pathlib import Path
from typing import Any

import pytest

from app.funds.filers import FILERS
from app.funds.load import load_filings, match_tickers, parse_holdings
from app.funds.lookup import fund_holders
from app.funds.names import readable
from app.funds.overview import fund_detail, overview
from app.funds.store import FundStore

from .agent_helpers import make_settings

VIKING, COATUE, TCI = "0001103804", "0001135730", "0001647251"


def table(*rows: tuple[str, str, float, float, str]) -> str:
    body = "".join(
        f"<ns1:infoTable><ns1:nameOfIssuer>{n}</ns1:nameOfIssuer><ns1:cusip>{c}</ns1:cusip><ns1:value>{v}</ns1:value>"
        f"<ns1:shrsOrPrnAmt><ns1:sshPrnamt>{s}</ns1:sshPrnamt><ns1:sshPrnamtType>SH</ns1:sshPrnamtType>"
        f"</ns1:shrsOrPrnAmt>{f'<ns1:putCall>{o}</ns1:putCall>' if o else ''}</ns1:infoTable>"
        for n, c, v, s, o in rows
    )
    return f'<ns1:informationTable xmlns:ns1="http://www.sec.gov/x">{body}</ns1:informationTable>'


def holding(cusip: str, shares: float, price: float) -> dict[str, Any]:
    return {"cusip": cusip, "kind": "shares", "issuer": cusip, "shares": shares, "value": shares * price}


def test_options_are_kept_apart_and_split_rows_are_added() -> None:
    xml = table(
        ("MICRON", "595112103", 1000, 10, ""),
        ("MICRON", "595112103", 500, 5, ""),
        ("MICRON", "595112103", 9000, 90, "Call"),
    )
    found = {h["kind"]: h for h in parse_holdings(xml)}
    assert found["shares"]["shares"] == 15 and found["shares"]["value"] == 1500
    assert found["call"]["value"] == 9000
    thousands = parse_holdings(table(("MICRON", "595112103", 1.5, 15, "")))
    assert thousands[0]["value"] == 1500
    with pytest.raises(ValueError):
        parse_holdings('<!DOCTYPE x [<!ENTITY a "b">]>' + xml)


@pytest.fixture
def store(tmp_path: Path) -> FundStore:
    s = FundStore(make_settings(tmp_path))
    q2, q3 = "2026-06-30", "2026-09-30"
    s.save_filing(VIKING, q2, "a", "2026-08-14", [holding("MU1", 100, 10), holding("X", 300, 10)])
    s.save_filing(VIKING, q3, "b", "2026-11-14", [holding("MU1", 150, 12), holding("X", 300, 14)])
    s.save_filing(COATUE, q2, "c", "2026-08-14", [holding("MU1", 50, 10)])
    s.save_filing(COATUE, q3, "d", "2026-11-14", [holding("X", 10, 14)])
    s.save_filing(TCI, q2, "e", "2026-08-14", [holding("X", 1, 10)])
    s.save_filing(TCI, q3, "f", "2026-11-14", [holding("MU1", 5, 12)])
    s.save_tickers([("MU1", "MU", "MICRON TECHNOLOGY"), ("X", "V", "VISA")])
    return s


def test_holders_show_what_each_fund_did(store: FundStore) -> None:
    found = store.holders("MU")
    assert found["funds_tracked"] == 3
    viking, tci = found["holders"]
    assert viking["fund"] == FILERS[VIKING] and viking["action"] == "added"
    assert viking["change"] == pytest.approx(0.5) and viking["share_of_fund"] == pytest.approx(0.3)
    assert tci["action"] == "new" and tci["change"] is None
    assert found["past_holders"] == [{"fund": FILERS[COATUE], "last_held": "2026-06-30", "value": 500.0}]
    assert found["known"] and store.holder_counts(["MU", "V", "NONE"]) == {"MU": 2, "V": 2, "NONE": 0}
    assert [r["ticker"] for r in store.most_held()] == ["V", "MU"]
    top = store.top_holdings(VIKING)
    assert top is not None and [h["ticker"] for h in top["holdings"]] == ["V", "MU"]


def test_a_stock_split_is_not_a_purchase(tmp_path: Path) -> None:
    s = FundStore(make_settings(tmp_path))
    for cik, after in ((VIKING, 400), (COATUE, 420), (TCI, 200)):
        s.save_filing(cik, "2026-06-30", "a", "2026-08-14", [holding("S", 100, 80)])
        s.save_filing(cik, "2026-09-30", "b", "2026-11-14", [holding("S", after, 21)])
    s.save_tickers([("S", "SPLT", "SPLIT CO")])
    actions = {h["fund"]: h["action"] for h in s.holders("SPLT")["holders"]}
    assert actions == {FILERS[VIKING]: "kept", FILERS[COATUE]: "added", FILERS[TCI]: "reduced"}


def test_only_new_filings_are_downloaded(tmp_path: Path) -> None:
    class Sec:
        downloads = 0

        def filings(self, cik: str) -> list[tuple[str, str, str]]:
            if cik == TCI:
                raise RuntimeError("offline")
            return [("2026-09-30", "b", "2026-11-14")] if cik == VIKING else []

        def holdings(self, cik: str, accession: str) -> list[dict[str, Any]]:
            self.downloads += 1
            return [holding("084670702", 1, 1)]

    s, sec = FundStore(make_settings(tmp_path)), Sec()
    assert load_filings(s, sec) == (1, 1)  # type: ignore[arg-type]
    assert load_filings(s, sec) == (0, 1) and sec.downloads == 1  # type: ignore[arg-type]

    s.save_filing(
        COATUE, "2026-09-30", "c", "2026-11-14", [holding("G54950103", 1, 1) | {"issuer": "SYSCO CORP"}]
    )
    kinds: list[str] = []

    class Client:
        def post(self, url: str, json: list[dict[str, str]]) -> Any:
            jobs = json
            kinds.extend(j["idType"] for j in json)

            class Reply:
                status_code = 200

                def raise_for_status(self) -> None: ...

                def json(self) -> list[dict[str, Any]]:
                    found = {"084670702": {"data": [{"ticker": "BRK/B", "name": "BERKSHIRE"}]}}
                    return [found.get(j["idValue"], {"error": "Invalid"}) for j in jobs]

            return Reply()

    assert match_tickers(s, Client()) == 2 and match_tickers(s, Client()) == 0  # type: ignore[arg-type]
    assert sorted(kinds) == ["ID_CINS", "ID_CUSIP"]
    assert s.holder_counts(["BRK-B", "SYY", "NONE"]) == {"BRK-B": 1, "SYY": 1, "NONE": 0}


def test_indian_stocks_have_no_fund_reports(tmp_path: Path) -> None:
    out = fund_holders(make_settings(tmp_path), "TCS.NS")
    assert out.us_symbol is None and "do not file 13F" in out.note
    assert fund_holders(make_settings(tmp_path), "INFY.NS").us_symbol == "INFY"


def test_a_stock_not_looked_up_yet_is_not_reported_as_unheld(store: FundStore, tmp_path: Path) -> None:
    store.save_filing("0001336528", "2026-09-30", "g", "2026-11-14", [holding("TGT1", 9, 9)])
    assert store.holder_counts(["MU", "TGT"]) == {"MU": 2}
    out = fund_holders(make_settings(tmp_path), "TGT")
    assert not out.known and "still being loaded" in out.note


def test_overview_counts_buyers_and_sellers(store: FundStore) -> None:
    found = overview(store)
    assert [f["name"] for f in found["funds"]] == sorted(FILERS[c] for c in (VIKING, COATUE, TCI))
    assert [(p["symbol"], p["funds"]) for p in found["popular"]] == [("V", 2), ("MU", 2)]
    moves = {m["symbol"]: (m["bought"], m["sold"]) for m in found["moves"]}
    # Micron: Viking added, TCI new, Coatue closed. Visa: Coatue new, TCI closed, Viking kept (a draw).
    assert moves == {"MU": (2, 1)}
    assert store.holders("MU")["history"] == [
        {"report_date": "2026-06-30", "funds": 2},
        {"report_date": "2026-09-30", "funds": 2},
    ]


def test_fund_detail_compares_with_the_quarter_before(store: FundStore) -> None:
    found = fund_detail(store, VIKING)
    assert found is not None
    visa, micron = found["holdings"]
    assert visa["symbol"] == "V" and visa["share"] == pytest.approx(0.7)
    assert visa["previous_share"] == pytest.approx(0.75)
    assert micron["name"] == "Micron Technology"
    assert [(h["value"], h["positions"]) for h in found["history"]] == [(4000, 2), (6000, 2)]
    assert fund_detail(store, "0") is None


@pytest.mark.parametrize(
    ("name", "short"),
    [
        ("TAIWAN SEMICONDUCTOR-SP ADR", "Taiwan Semiconductor"),
        ("SK HYNIX INC-ADR", "SK Hynix"),
        ("NU HOLDINGS LTD/CAYMAN ISL-A", "Nu Holdings"),
        ("Alphabet Inc. (Class A)", "Alphabet A"),
        ("Tesla, Inc.", "Tesla"),
        ("Coca-Cola Company (The)", "Coca-Cola"),
        ("SHOPIFY INC - CLASS A", "Shopify"),
    ],
)
def test_readable_names(name: str, short: str) -> None:
    assert readable(name) == short
