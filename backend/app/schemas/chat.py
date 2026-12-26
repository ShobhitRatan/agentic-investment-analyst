"""Chat over the saved data."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.data.markets import MarketCode
from app.schemas.analysis import RiskProfile

CHAT_DISCLAIMER = "Answers come from saved data and can be incomplete or out of date. Not investment advice."


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500, examples=["Which funds hold Micron?"])
    history: list[ChatMessage] = Field(default_factory=list, max_length=20)  # oldest first
    market: MarketCode = MarketCode.US
    risk_profile: RiskProfile = "moderate"


class ChatSource(BaseModel):
    title: str
    source: str


class ChatFact(BaseModel):
    title: str
    source: str
    lines: list[str]
    note: str = ""


class ChatStock(BaseModel):
    symbol: str
    name: str


class ChatReply(BaseModel):
    answer: str  # markdown
    written_by: Literal["model", "data"]  # data: the facts themselves, without a model
    sources: list[ChatSource] = Field(default_factory=list)
    stocks: list[ChatStock] = Field(default_factory=list)  # stocks the answer is about
    disclaimer: str = CHAT_DISCLAIMER
