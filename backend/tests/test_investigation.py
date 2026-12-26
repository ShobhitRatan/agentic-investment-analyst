from datetime import date

from app.agents.relevance import headline_is_about, split_headlines
from app.agents.tools import fundamental_assessment
from app.agents.verify import allowed_numbers, verify_labeled_claims, verify_numbers
from app.data.markets import MarketCode
from app.data.peers import normalize_sector, sector_peers
from app.schemas.fundamentals import Fundamentals, NewsItem


def test_headline_filter_keeps_the_company_and_drops_the_rest() -> None:
    assert headline_is_about("AAPL", "Apple Inc.", "Apple raises iPhone prices")
    assert headline_is_about("AAPL", "Apple Inc.", "AAPL hits a record")
    assert not headline_is_about("AAPL", "Apple Inc.", "Nvidia leads the chip rally")
    assert not headline_is_about("AAPL", "Apple Inc.", "Pineapple prices rose this week")
    assert not headline_is_about("AAPL", None, "Apple raises iPhone prices")
    kept, dropped = split_headlines(
        "AAPL",
        "Apple Inc.",
        [NewsItem(title="Apple opens a store"), NewsItem(title="Savings accounts beat bitcoin")],
    )
    assert [item.title for item in kept] == ["Apple opens a store"]
    assert dropped == ["Savings accounts beat bitcoin"]


def test_peer_score_replaces_absolute_thresholds() -> None:
    company = Fundamentals(
        symbol="AAPL",
        quote_type="EQUITY",
        profit_margin=0.28,
        return_on_equity=0.40,
        debt_to_equity=0.8,
        revenue_growth=0.12,
        earnings_growth=0.14,
        trailing_pe=38.0,
        free_cash_flow=1e9,
    )
    peers = [
        company.model_copy(update={"symbol": f"P{i}", "trailing_pe": pe, "profit_margin": margin})
        for i, (pe, margin) in enumerate(((20.0, 0.10), (25.0, 0.12), (30.0, 0.15), (45.0, 0.18)))
    ]
    absolute = fundamental_assessment(company, date(2026, 12, 4))
    relative = fundamental_assessment(company, date(2026, 12, 4), peers)
    assert "absolute thresholds, not compared with sector peers" in absolute.flags
    assert relative.peer_count == 4
    assert any(flag.startswith("scored against") for flag in relative.flags)
    assert relative.peer_medians["trailing_pe"] == 27.5
    assert relative.score != absolute.score


def test_labeled_claim_rejects_the_wrong_score() -> None:
    state = {
        "fundamental": {"score": 0.7143, "metrics": {"trailing_pe": 38.5}},
        "forecast": {"vol_outlook": {"p_rise": 0.2248}},
    }
    assert verify_labeled_claims("Fundamental score +0.71.", state) == []
    issues = verify_labeled_claims("Fundamental score of 0.8.", state)
    assert issues and "0.8" in issues[0]
    inverted = verify_labeled_claims("22.48% probability of easing", state)
    assert inverted and "22.48" in inverted[0]
    regime = verify_labeled_claims("22.5% probability of an easing regime", state)
    assert regime and "22.5" in regime[0]
    slipped = verify_labeled_claims(
        "a 22.48% probability that near-term volatility eases over the next 21 days",
        state,
    )
    assert slipped and "22.48" in slipped[0]
    assert verify_labeled_claims("77.52% chance volatility eases", state) == []
    assert (
        verify_labeled_claims(
            "77.52% chance volatility eases, with historical accuracy of 66.87%",
            state,
        )
        == []
    )
    assert verify_labeled_claims("77.52% probability of volatility easing", state) == []
    allowed = allowed_numbers({"next_earnings_date": "2027-01-28"})
    assert verify_numbers("Next earnings are in 2027.", allowed) == []
    assert verify_numbers("Next earnings are in 2028.", allowed)


def test_volatility_direction_must_match_the_outlook() -> None:
    eases = {"forecast": {"vol_outlook": {"p_rise": 0.16}}}
    assert verify_labeled_claims("Volatility will ease.", eases) == []
    assert verify_labeled_claims("Volatility is likely to rise.", eases)
    assert verify_labeled_claims("A 16% probability that volatility will rise.", eases) == []
    assert verify_labeled_claims("A 84% probability that short-term volatility will rise.", eases)
    rises = {"forecast": {"vol_outlook": {"p_rise": 0.8}}}
    assert verify_labeled_claims("Volatility is likely to rise.", rises) == []


def test_large_amounts_may_be_written_with_a_unit() -> None:
    allowed = allowed_numbers({"free_cash_flow": 28318750720.0})
    assert verify_numbers("Free cash flow is $28.3 billion.", allowed) == []
    assert verify_numbers("Free cash flow is $28,319 million.", allowed) == []
    assert verify_numbers("Free cash flow is $28.4 billion.", allowed)
    assert verify_numbers("Free cash flow is $28.3 million.", allowed)


def test_sector_names_line_up_across_sources() -> None:
    assert normalize_sector("Technology") == normalize_sector("Information Technology")
    peers = sector_peers(MarketCode.US, "AAPL", "Technology", limit=3)
    assert peers and "AAPL" not in peers
