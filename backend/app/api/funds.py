"""13F fund holdings."""

from __future__ import annotations

from typing import cast

from fastapi import APIRouter, HTTPException, Request

from app.config import Settings
from app.data.thirteenf import fund_detail, load_book, overview, ticker_holders

router = APIRouter(prefix="/api/funds", tags=["funds"])


def _book(request: Request) -> dict:
    settings = cast(Settings, request.app.state.settings)
    book = load_book(settings.data_dir)
    if not book:
        raise HTTPException(status_code=503, detail="Fund reports are not available yet.")
    return book


@router.get("")
def list_funds(request: Request) -> dict:
    return overview(_book(request))


@router.get("/fund/{fund_id}")
def get_fund(fund_id: str, request: Request) -> dict:
    detail = fund_detail(_book(request), fund_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Fund not found")
    return detail


@router.get("/{ticker}")
def holders_for_ticker(ticker: str, request: Request) -> dict:
    return ticker_holders(_book(request), ticker)
