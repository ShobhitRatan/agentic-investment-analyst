"""Save every new headline, and label as many as the time budget allows (newest first)."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Sequence
from datetime import UTC, datetime

from app.agents.llm import build_llm, build_sentiment_llms
from app.agents.relevance import headline_is_about
from app.agents.sentiment import BATCH_SIZE, Label, average_labels, label_headlines
from app.config import Settings
from app.data.markets import MarketCode
from app.data.service import MarketDataService
from app.data.universes import names_of
from app.paper.store import PaperStore

log = logging.getLogger(__name__)


async def save_headlines(
    store: PaperStore,
    service: MarketDataService,
    market: MarketCode,
    symbols: Sequence[str],
) -> tuple[int, int]:
    """(new headlines, stocks whose news could not be fetched)."""
    limit = asyncio.Semaphore(4)
    names = names_of(market)
    now = datetime.now(UTC).isoformat(timespec="seconds")

    async def one(symbol: str) -> list[tuple[str | None, ...]] | None:
        async with limit:
            try:
                items = await service.get_news(symbol, market) or []
            except Exception as exc:  # one stock's news must not stop the others
                log.warning("no news for %s: %s", symbol, exc)
                return None
        return [
            (symbol, n.title, market.value, n.publisher, n.url,
             n.published_at.isoformat() if n.published_at else None, now)
            for n in items
            if headline_is_about(symbol, names.get(symbol), n.title, n.summary)
        ]  # fmt: skip

    fetched = await asyncio.gather(*(one(s) for s in symbols))
    new = store.write(
        "INSERT INTO headlines (symbol, title, market, publisher, url, published_at, first_seen) "
        "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
        [row for rows in fetched if rows for row in rows],
    )
    return new, sum(rows is None for rows in fetched)


async def label_new_headlines(
    store: PaperStore, settings: Settings, symbols: Sequence[str] | None = None
) -> int:
    """Average label of both models per headline, using the same prompt as the benchmark."""
    main = await build_llm(settings)
    if not main.enabled:
        log.warning("headlines saved but not labeled: %s", main.reason)
        return 0
    only = f"AND symbol IN ({', '.join('?' * len(symbols))}) " if symbols else ""
    rows = store.query(
        f"SELECT symbol, title FROM headlines WHERE score IS NULL {only}"
        "ORDER BY published_at DESC NULLS LAST, first_seen DESC, symbol, title LIMIT ?",
        *(symbols or []),
        settings.paper_news_labels_per_run,
    )
    titles = [r["title"] for r in rows]
    answers: dict[str, list[list[Label] | None]] = {}
    for llm in await build_sentiment_llms(settings, main):  # one model at a time: 2.5 GB of RAM each
        batches = []
        for i in range(0, len(titles), BATCH_SIZE):
            labels, error = await label_headlines(llm, titles[i : i + BATCH_SIZE], "the company's stock", {})
            if labels is None:
                log.warning("%s could not label a batch: %s", llm.name, error)
            batches.append(labels)
        answers[llm.name] = batches
    updates = []
    for b, i in enumerate(range(0, len(titles), BATCH_SIZE)):
        given = {name: labels for name, batches in answers.items() if (labels := batches[b]) is not None}
        if not given:
            continue  # tried again on the next run
        for j, value in enumerate(average_labels(list(given.values()))):
            per_model = json.dumps({name: labels[j] for name, labels in given.items()})
            updates.append((value, per_model, rows[i + j]["symbol"], rows[i + j]["title"]))
    return store.write("UPDATE headlines SET score = ?, labels = ? WHERE symbol = ? AND title = ?", updates)
