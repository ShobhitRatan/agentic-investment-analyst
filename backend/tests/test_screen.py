from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.agents.llm import LLM
from app.main import create_app
from app.schemas.screen import DurabilityRow, QualityRow, Result, Screen
from app.screen.evidence import Source, filing_parts, quoted
from app.screen.figures import Figures, Year, cyclical_checks, peak_risk, read_years, tech_checks
from app.screen.publish import publish
from app.screen.run import VALUATION, Checked, Judged, Screener, verdict_for
from app.screen.skill import SkillMissingError, load_skill
from app.screen.store import ScreenStore
from app.screen.web import Hit, Web, parse_duckduckgo

from .agent_helpers import make_market_service, make_settings


def rows(passed: int, **named: Result) -> list[QualityRow]:
    results: dict[str, Result] = {
        f"check {i}": "pass" if i < passed else "fail" for i in range(8 - len(named))
    }
    results |= {k.replace("_", " "): v for k, v in named.items()}
    return [QualityRow(name=k, result=v, reason="", computed=True) for k, v in results.items()]


@pytest.mark.parametrize(
    ("durability", "passed", "verdict"),
    [(4.0, 6, "PROCEED"), (4.0, 5, "MONITOR"), (3.5, 6, "MONITOR WITH CAUTION"), (3.5, 5, "PASS")],
)
def test_the_two_scores_decide_the_verdict(durability: float, passed: int, verdict: str) -> None:
    assert verdict_for("tech", durability, rows(passed), [], 1)[0] == verdict


def test_price_alone_never_blocks_a_cyclical_company() -> None:
    dear = rows(5)[:7] + [QualityRow(name=VALUATION, result="fail", reason="", computed=True)]
    assert verdict_for("cyclical", 4.0, dear, [], 0)[0] == "PROCEED"


def test_tech_rules_hold_a_company_back() -> None:
    verdict, why = verdict_for("tech", 5, rows(7, Reasonable_Valuation="fail"), [], 1)
    assert verdict == "MONITOR" and "Reasonable Valuation" in why
    leaks = [QualityRow(name="Surplus capture", result="fail", reason="", computed=False)]
    assert verdict_for("tech", 5, rows(8), leaks, 0)[0] == "PASS"
    assert verdict_for("tech", 5, rows(8), leaks, 1)[0] == "MONITOR"


def test_a_quote_must_be_in_a_source() -> None:
    sources = [
        Source("a", None, "Nothing here."),
        Source("b", None, "It runs 27 plants, more than any rival."),
    ]
    assert quoted("runs 27 plants more than any rival", 1, sources) == 1  # the model named the wrong source
    assert quoted("runs 40 plants more than any rival", 2, sources) is None
    assert quoted("27 plants", 2, sources) is None  # too short to prove anything
    given = [
        Checked(
            name="Recurring", result="pass", reason="yes", quote="made up words that are nowhere", source=1
        )
    ]
    (row,) = Screener._checked(["Recurring"], given, sources)
    assert row.result == "unknown"
    with pytest.raises(ValueError):
        Judged(name="x", score=0.7, reason="", quote="", source=1)


def test_filing_parts_skip_the_contents_page() -> None:
    text = "Item 1. Business 4 Item 1A. Risks 9 Item 7. MD&A 30 Item 1. Business " + "We sell pumps. " * 20
    text += "Item 1A. Risk " + "Steel costs. " * 20 + "Item 7. Results " + "Sales rose. " * 20
    found = filing_parts(text)
    assert "We sell pumps." in found and "Steel costs." in found and "Sales rose." in found


def years(**series: list[float]) -> list[Year]:
    count = len(next(iter(series.values())))
    return [Year(end=str(2020 + i), **{k: v[i] for k, v in series.items()}) for i in range(count)]


def test_figures_decide_the_computed_checks() -> None:
    figures = Figures("Semiconductors", "USD", years(
        revenue=[100, 100, 100, 200], operating_income=[10, 10, 10, 100], ebitda=[20, 20, 20, 120],
        free_cash=[5, -5, 5, 60], operating_cash=[10, 5, 10, 70], net_debt=[50, 50, 50, 300],
        invested_capital=[100, 100, 100, 200],
    ), 1000)  # fmt: skip
    results = {r.name: r.result for r in cyclical_checks(figures)}
    assert results["Through-cycle FCF"] == "pass" and results["Balance sheet"] == "fail"
    assert results["Returns on capital"] == "pass" and results[VALUATION] == "fail" and peak_risk(figures)
    empty = Figures("Banks - Regional", "INR")
    assert {r.result for r in cyclical_checks(empty)} == {"unknown"}
    assert {r.result for r in tech_checks(empty, None)} == {"unknown"}


def test_net_debt_is_worked_out_when_the_provider_leaves_it_out() -> None:
    end = pd.Timestamp("2025-12-31")
    income = pd.DataFrame({end: {"Total Revenue": 10.0}})
    balance = pd.DataFrame({end: {"Total Debt": 1.0, "Cash And Cash Equivalents": 4.0}})
    (year,) = read_years(income, balance, pd.DataFrame())
    assert year.net_debt == -3 and year.end == "2025-12-31" and year.free_cash is None


def test_search_results_and_page_limits() -> None:
    page = (
        '<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fx.com%2Fa">A <b>page</b></a>'
        '<a class="result__snippet" href="x">Some <b>text</b></a>'
        '<a class="result__a" href="https://duckduckgo.com/y.js?ad=1">Advert</a>'
    )
    assert parse_duckduckgo(page) == [Hit("A page", "https://x.com/a", "Some text")]
    web = Web()
    assert web.read("https://example.com/not-found-by-a-search") == ""
    web.seen["http://127.0.0.1:8000/"] = Hit("", "http://127.0.0.1:8000/", "")
    assert web.read("http://127.0.0.1:8000/") == ""  # this computer's own network
    web.close()


def test_the_skill_is_read_from_its_folder(tmp_path: Path) -> None:
    with pytest.raises(SkillMissingError):
        load_skill(tmp_path)
    main, tech = tmp_path / "public-company-screen", tmp_path / "investment-tech-company-screen"
    (tech / "references").mkdir(parents=True)
    (tech / "scripts").mkdir()
    main.mkdir()
    (tech / "SKILL.md").write_text("tech")
    for name in ("rajaram-8-moats.md", "green-lead-edge-8.md", "scoring-matrix.md"):
        (tech / "references" / name).write_text(name)
    (tech / "scripts" / "build_scorecard.py").write_text('MOATS = ["Data"]\nCRITERIA = ["Growth Rate"]\n')

    def table(names: str) -> str:
        return "| Name | Read |\n|---|---|\n" + "".join(f"| {names}{i} | x |\n" for i in range(8))

    (main / "SKILL.md").write_text(f"### Phase 2\n{table('d')}\n### Phase 3\n{table('q')}\n### Phase 4\n")
    skill = load_skill(tmp_path)
    assert skill.durability == [f"d{i}" for i in range(8)] and skill.quality[7] == "q7"
    assert skill.scorecard.MOATS == ["Data"] and "scoring-matrix" in skill.tech


def example(symbol: str = "AAPL", **changes: Any) -> Screen:
    base: dict[str, Any] = {
        "symbol": symbol, "name": "Apple", "screened_at": datetime(2026, 12, 26, tzinfo=UTC),
        "screened_on": date(2026, 12, 26), "model": "m", "path": "cyclical", "path_reason": "",
        "durability": 5,
        "durability_rows": [DurabilityRow(name="Scale", score=1, reason="big")], "quality_rows": rows(6),
        "quality_passed": 6, "quality_counted": 7, "verdict": "PROCEED",
        "verdict_reason": "", "preliminary": False,
    }  # fmt: skip
    return Screen(**base | changes)


def test_the_newest_screen_is_served(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    store = ScreenStore(settings)
    store.save(example())
    store.save(example(screened_at=datetime(2026, 12, 27, tzinfo=UTC), verdict="PASS"))
    store.close()
    with TestClient(create_app(settings, make_market_service(settings), LLM(None, "none"))) as client:
        assert client.get("/api/market/AAPL/screen").json()["verdict"] == "PASS"
        assert client.get("/api/market/MSFT/screen").json() is None


def test_screens_are_copied_to_the_live_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = make_settings(tmp_path)
    local = ScreenStore(settings)
    local.save(example())
    local.close()
    live = ScreenStore(make_settings(tmp_path / "live"))
    first = ScreenStore
    monkeypatch.setattr(
        "app.screen.publish.ScreenStore", lambda s: live if s.paper_database_url else first(s)
    )
    assert publish(settings.model_copy(update={"paper_database_url": "postgresql://live"})) == 1
    saved = ScreenStore(make_settings(tmp_path / "live"))
    assert saved.latest(["AAPL"])["AAPL"].verdict == "PROCEED"
    saved.close()
