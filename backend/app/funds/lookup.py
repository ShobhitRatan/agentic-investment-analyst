"""Fund holders of a stock on either market."""

from __future__ import annotations

from app.config import Settings
from app.funds.store import FundStore
from app.schemas.funds import FundHoldersOut

US_NOTE = (
    "From 13F reports, which large US investors file up to 45 days after each quarter. They list US-listed "
    "shares only, not short positions or cash. Funds may have traded since."
)
INDIA_NOTE = (
    "Funds do not file 13F reports for shares listed in India, so there is no fund data for this stock."
)
ADR_NOTE = "Shares listed in India are not in 13F reports. These holdings are the company's US shares. "
LOADING_NOTE = "Fund reports for this stock are still being loaded, so it is not known yet who holds it."
# Indian companies whose shares also trade in the US as depositary receipts.
US_LISTING = {
    "HDFCBANK.NS": "HDB",
    "ICICIBANK.NS": "IBN",
    "INFY.NS": "INFY",
    "WIPRO.NS": "WIT",
    "DRREDDY.NS": "RDY",
}


def fund_holders(settings: Settings, symbol: str) -> FundHoldersOut:
    indian = symbol.endswith((".NS", ".BO"))
    us_symbol = US_LISTING.get(symbol.replace(".BO", ".NS")) if indian else symbol
    if us_symbol is None:
        return FundHoldersOut(symbol=symbol, us_symbol=None, note=INDIA_NOTE)
    store = FundStore(settings)
    try:
        found = store.holders(us_symbol)
    finally:
        store.close()
    if not found["known"]:
        return FundHoldersOut(symbol=symbol, us_symbol=us_symbol, note=LOADING_NOTE, **found)
    note = ADR_NOTE + US_NOTE if indian else US_NOTE
    return FundHoldersOut(symbol=symbol, us_symbol=us_symbol, note=note, **found)
