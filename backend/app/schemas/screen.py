"""Business quality screen of one company: durability, financial quality and the verdict from both."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field

Path = Literal["tech", "cyclical"]
Verdict = Literal["PROCEED", "MONITOR", "MONITOR WITH CAUTION", "PASS"]
Result = Literal["pass", "partial", "fail", "unknown"]


class ScreenSource(BaseModel):
    title: str
    url: str | None = None


class DurabilityRow(BaseModel):
    name: str
    score: float  # 0, 0.5 or 1
    reason: str
    quote: str = ""  # found word for word in the source
    source: int | None = None  # position in `sources`


class QualityRow(BaseModel):
    name: str
    result: Result
    reason: str
    computed: bool  # True: worked out from reported figures. False: judged by the model
    context_only: bool = False  # shown, but not counted
    quote: str = ""
    source: int | None = None


class ScreenBrief(BaseModel):
    verdict: Verdict
    path: Path
    durability: float
    quality_passed: int
    quality_counted: int
    preliminary: bool  # some checks had no data
    undecided: bool = False  # PASS only because of checks without data
    screened_on: date


class Screen(ScreenBrief):
    symbol: str
    name: str
    screened_at: datetime
    model: str
    path_reason: str
    durability_rows: list[DurabilityRow]
    quality_rows: list[QualityRow]
    repricing_rows: list[QualityRow] = Field(default_factory=list)  # tech path only
    verdict_reason: str
    peak_risk: bool = False  # margins far above their own average
    capital_cycle_weight: Literal["high", "medium", "low"] = "medium"
    questions: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    sources: list[ScreenSource] = Field(default_factory=list)

    def brief(self) -> ScreenBrief:
        return ScreenBrief(**{k: getattr(self, k) for k in ScreenBrief.model_fields})
