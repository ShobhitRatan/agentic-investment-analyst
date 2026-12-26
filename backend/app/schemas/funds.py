"""Which large US investors hold a stock (13F reports)."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class HolderCount(BaseModel):
    report_date: date
    funds: int


class FundHolder(BaseModel):
    fund_id: str
    fund: str
    report_date: date  # end of the quarter the report describes
    filed: date
    shares: float
    value: float  # US dollars
    share_of_fund: float  # of the shares the fund reports
    action: Literal["new", "added", "reduced", "kept", "unknown"]  # against the quarter before
    change: float | None  # in shares, corrected for a stock split


class PastHolder(BaseModel):
    fund: str
    last_held: date
    value: float


class FundHoldersOut(BaseModel):
    symbol: str
    us_symbol: str | None  # the US-listed ticker looked up; None when there is none
    funds_tracked: int = 0
    known: bool = True  # False while the security codes are still being loaded: holders may be missing
    holders: list[FundHolder] = Field(default_factory=list)
    past_holders: list[PastHolder] = Field(default_factory=list)  # held in the last five quarters
    history: list[HolderCount] = Field(default_factory=list)  # holders by quarter, oldest first
    note: str


class FundRef(BaseModel):
    id: str
    name: str
    value: float  # US dollars, reported US-listed shares
    report_date: date


class PopularStock(BaseModel):
    symbol: str
    name: str
    funds: int  # how many followed funds hold it
    value: float


class StockMove(BaseModel):
    symbol: str
    name: str
    bought: int  # funds that opened or added to a position in the newest quarter
    sold: int  # funds that cut or closed one


class FundsOverview(BaseModel):
    report_date: date | None
    funds: list[FundRef]
    popular: list[PopularStock]
    moves: list[StockMove]  # most bought first, most sold last


class FundPosition(BaseModel):
    symbol: str | None
    name: str
    value: float
    share: float  # of the shares the fund reports
    previous_share: float | None  # one quarter earlier; 0 when it was not held


class FundQuarter(BaseModel):
    report_date: date
    value: float
    positions: int


class FundDetail(BaseModel):
    id: str
    name: str
    report_date: date
    filed: date
    holdings: list[FundPosition]
    history: list[FundQuarter]  # oldest first
