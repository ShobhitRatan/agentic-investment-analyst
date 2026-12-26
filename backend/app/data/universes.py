"""Larger stock lists for training, across all sectors, mostly listed for 10+ years.

These are companies that are large *today* (Dec 2026), so they include past winners and leave out
companies that failed (survivorship bias). Compare strategies with each other on the same list; do
not read the absolute returns as what an investor would have earned.

Left out because Yahoo does not adjust their prices for a demerger or bonus issue, which shows up as
a crash that never happened: VEDL (2026-04-30), TRENT (2026-01-01), CONCOR (2025-01-01).
"""

from __future__ import annotations

import csv
from pathlib import Path

from app.data.markets import MarketCode

UNIVERSE_DIR = Path(__file__).parent / "universe"

_US = """
AAPL MSFT GOOGL AMZN NVDA META JPM JNJ XOM PG KO WMT UNH HD BAC
AVGO ORCL CRM ADBE CSCO INTC AMD QCOM TXN IBM ACN INTU AMAT MU ADI NOW NFLX DIS CMCSA VZ T TMUS
V MA AXP GS MS WFC C BLK SCHW USB PNC COF MET AIG SPGI
LLY PFE MRK ABBV ABT TMO DHR BMY AMGN GILD MDT ISRG CVS CI SYK
PEP COST MDLZ CL MO PM TGT KMB GIS
TSLA MCD NKE LOW SBUX BKNG TJX F GM
CVX COP SLB EOG
CAT BA HON GE UPS FDX LMT RTX DE MMM UNP EMR
LIN SHW FCX NEM NEE DUK SO AMT PLD SPG
"""

_IN = """
RELIANCE TCS HDFCBANK INFY ICICIBANK HINDUNILVR ITC SBIN BHARTIARTL LT KOTAKBANK AXISBANK MARUTI
SUNPHARMA TITAN
WIPRO HCLTECH TECHM MPHASIS PERSISTENT COFORGE OFSS
BAJFINANCE BAJAJFINSV INDUSINDBK BANKBARODA PNB CANBK FEDERALBNK IDFCFIRSTB CHOLAFIN SHRIRAMFIN
MUTHOOTFIN LICHSGFIN PFC RECLTD MFSL
DRREDDY CIPLA LUPIN DIVISLAB AUROPHARMA TORNTPHARM BIOCON APOLLOHOSP GLENMARK ZYDUSLIFE
NESTLEIND BRITANNIA DABUR MARICO GODREJCP COLPAL TATACONSUM UBL
M&M BAJAJ-AUTO HEROMOTOCO EICHERMOT TVSMOTOR ASHOKLEY BOSCHLTD MRF BHARATFORG BALKRISIND
ASIANPAINT PIDILITIND BERGEPAINT HAVELLS VOLTAS PAGEIND JUBLFOOD
ULTRACEMCO SHREECEM AMBUJACEM ACC GRASIM RAMCOCEM
TATASTEEL JSWSTEEL HINDALCO SAIL NMDC COALINDIA JINDALSTEL
ONGC BPCL IOC GAIL PETRONET HINDPETRO NTPC POWERGRID TATAPOWER
ADANIPORTS ADANIENT SIEMENS ABB BEL BHEL CUMMINSIND DLF GODREJPROP UPL
"""

LARGE_UNIVERSE: dict[MarketCode, list[str]] = {
    MarketCode.US: _US.split(),
    MarketCode.IN: [f"{s}.NS" for s in _IN.split()],
}


def sectors_of(market: MarketCode) -> dict[str, str]:
    with (UNIVERSE_DIR / f"{market.value}.csv").open(encoding="utf-8", newline="") as f:
        return {row["symbol"]: row["sector"] for row in csv.DictReader(f)}


def names_of(market: MarketCode) -> dict[str, str]:
    """Company names of the index members."""
    with (UNIVERSE_DIR / f"{market.value}.csv").open(encoding="utf-8", newline="") as f:
        return {row["symbol"]: row["name"] for row in csv.DictReader(f) if row["name"]}


def index_universe(market: MarketCode) -> list[str]:
    """S&P 500 / Nifty 500 members that passed the data checks (scripts/build_universe.py)."""
    with (UNIVERSE_DIR / f"{market.value}.csv").open(encoding="utf-8", newline="") as f:
        return [row["symbol"] for row in csv.DictReader(f) if not row["excluded"]]
