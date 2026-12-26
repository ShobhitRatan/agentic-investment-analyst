"""Sector peers from the index universe, used to score fundamentals relatively."""

from __future__ import annotations

import csv

from app.data.markets import MarketCode
from app.data.universes import UNIVERSE_DIR

# Yahoo sector names and the universe CSV do not use the same labels.
_SECTORS = {
    "technology": "information technology",
    "information technology": "information technology",
    "healthcare": "health care",
    "health care": "health care",
    "financial services": "financials",
    "financials": "financials",
    "consumer cyclical": "consumer discretionary",
    "consumer discretionary": "consumer discretionary",
    "consumer defensive": "consumer staples",
    "consumer staples": "consumer staples",
    "basic materials": "materials",
    "materials": "materials",
    "communication services": "communication services",
    "industrials": "industrials",
    "energy": "energy",
    "utilities": "utilities",
    "real estate": "real estate",
}


def normalize_sector(sector: str | None) -> str:
    key = (sector or "").strip().lower()
    return _SECTORS.get(key, key)


def sector_peers(market: MarketCode, symbol: str, sector: str | None, limit: int = 8) -> list[str]:
    wanted = normalize_sector(sector)
    if not wanted:
        return []
    path = UNIVERSE_DIR / f"{market.value}.csv"
    peers: list[str] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("excluded"):
                continue
            peer = row["symbol"]
            if peer == symbol or normalize_sector(row.get("sector")) != wanted:
                continue
            peers.append(peer)
            if len(peers) >= limit:
                break
    return peers
