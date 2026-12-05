"""PortfolioAgent (batch mode): rank analyzed tickers and flag concentration. Deterministic."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.schemas.analysis import AnalysisReport, PortfolioSummary, RankedTicker

HIGH_CORRELATION = 0.8


def correlation_matrix(closes: dict[str, pd.Series], lookback: int = 252) -> pd.DataFrame | None:
    """Correlation of daily log returns on dates where every market traded."""
    if len(closes) < 2:
        return None
    frame = pd.DataFrame({k: v.set_axis(pd.DatetimeIndex(v.index).normalize()) for k, v in closes.items()})
    returns = pd.DataFrame(np.log(frame.dropna())).diff().dropna().iloc[-lookback:]
    if len(returns) < 30:
        return None
    corr: pd.DataFrame = returns.corr()
    return corr


def summarize_portfolio(reports: dict[str, AnalysisReport], closes: dict[str, pd.Series]) -> PortfolioSummary:
    ordered = sorted(reports.values(), key=lambda r: r.score, reverse=True)
    ranking = [
        RankedTicker(
            rank=i + 1,
            symbol=r.symbol,
            action=r.action,
            score=r.score,
            confidence=r.confidence,
            position_size_pct=r.decision.position_size_pct,
        )
        for i, r in enumerate(ordered)
    ]
    notes: list[str] = []
    corr = correlation_matrix(closes)
    corr_out = None
    if corr is not None:
        symbols = [str(c) for c in corr.columns]
        matrix = corr.to_numpy(dtype=float)
        corr_out = {
            a: {b: round(float(matrix[i, j]), 4) for j, b in enumerate(symbols)}
            for i, a in enumerate(symbols)
        }
        for i, a in enumerate(symbols):
            for j in range(i + 1, len(symbols)):
                b, c = symbols[j], float(matrix[i, j])
                if c > HIGH_CORRELATION:
                    notes.append(
                        f"{a} and {b} are highly correlated ({c:.2f}): "
                        "holding both adds little diversification."
                    )
    currencies = {r.currency for r in reports.values()}
    if len(currencies) > 1:
        notes.append(f"Positions span {' and '.join(sorted(currencies))}; currency risk is not modeled.")
    buys = [r for r in ranking if r.action == "buy"]
    total = sum(r.position_size_pct for r in buys)
    if total > 1:
        notes.append(f"Suggested buy sizes add up to {total * 100:.1f}% of the portfolio; scale them down.")
    return PortfolioSummary(ranking=ranking, correlation=corr_out, notes=notes)
