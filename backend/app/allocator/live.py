"""Today's ranking from the current portfolio agent, for the risk levels where it passed its test."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from app.allocator.panel import ACTIONS, RISKS, SIGNALS, build_panel, invested_share, scores
from app.allocator.policy import AllocatorPolicy
from app.models.registry import ModelNotFoundError, ModelRegistry

ALLOCATOR = "ppo_portfolio"
DAILY_FILE = "test_returns.parquet"  # the agent's daily returns in its test years, per risk level
REPLAY = 252  # sessions of past decisions repeated first, because the last action is an input


def agent_rankings(
    registry: ModelRegistry, market: str, close: pd.DataFrame, sectors: Mapping[str, str], count: int
) -> dict[str, dict[str, Any]]:
    """Per passed risk level: the best stocks in order, and the share of the usual amount to invest."""
    try:
        model, version = registry.load(market, ALLOCATOR)
    except ModelNotFoundError:
        return {}
    policy: AllocatorPolicy = model
    record = registry.record(market, ALLOCATOR, version)
    passed = [r for r in RISKS if record["metrics"]["risks"][r]["passed"]]
    if not passed:
        return {}
    panel = build_panel(close, sectors)
    today = len(panel.dates) - 1
    period = panel.dates.to_period(record["params"]["every"])
    earlier = [t for t in range(max(today - REPLAY, 0), today) if period[t] != period[t + 1]]
    out = {}
    for risk in passed:
        action = np.zeros(ACTIONS)
        for t in [*earlier, today]:
            action = policy.act(panel.state[t], risk, action)
        ranked = scores(panel, today, action)
        best = [i for i in np.argsort(-ranked, kind="stable")[:count] if ranked[i] > -np.inf]
        out[risk] = {
            "version": version,
            "symbols": [panel.symbols[i] for i in best],
            "invested": round(invested_share(action), 4),
            "tilts": {s: round(float(a), 3) for s, a in zip(SIGNALS, action, strict=False)},
        }
    return out
