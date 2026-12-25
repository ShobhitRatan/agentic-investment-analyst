"""Compare local LLMs on the two jobs the agents give them.

    python scripts/compare_llms.py sentiment            # needs .data/llm_eval/sent_valid.csv
    python scripts/compare_llms.py text --tickers AAPL JPM RELIANCE.NS

sentiment: labels headlines from the Twitter Financial News Sentiment validation set (MIT license,
https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment, file sent_valid.csv),
equal numbers per class. The first half picks the setup, the second half gives the score to quote.
text: runs the real analysis graph and records how often each model's text passes the number check.
Raw answers are saved in .data/llm_eval/.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from langgraph.checkpoint.memory import InMemorySaver
from sklearn.metrics import accuracy_score, f1_score

from app.agents.graph import build_graph
from app.agents.llm import LLM, ollama_llm
from app.agents.nodes import AgentDeps
from app.agents.sentiment import BATCH_SIZE, INSTRUCTIONS, label_headlines
from app.config import Settings
from app.data.service import MarketDataService
from app.features.service import FeatureService
from app.models.predict import Forecaster
from app.models.registry import ModelRegistry

MODELS = ("qwen2.5:3b-instruct", "llama3.2:3b")
CLASSES = {0: "negative", 1: "positive", 2: "neutral"}
VALUE = {"negative": -1, "neutral": 0, "positive": 1}


def unload(settings: Settings, model: str) -> None:
    """Free the model's memory (~2.5 GB) before the next one loads."""
    httpx.post(f"{settings.ollama_base_url}/api/generate", json={"model": model, "keep_alive": 0}, timeout=30)


def load_headlines(path: Path, per_class: int) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["text"] = df["text"].map(lambda t: re.sub(r"\s*https?://\S+", "", t).strip())
    df = df[df["text"].str.len() > 15].drop_duplicates("text")
    parts = [g.sample(per_class, random_state=0) for _, g in df.groupby("label")]
    out = pd.concat(parts).sample(frac=1, random_state=0).reset_index(drop=True)
    out["gold"] = out["label"].map(CLASSES)
    return out


async def run_sentiment(settings: Settings, out_dir: Path, per_class: int) -> None:
    df = load_headlines(out_dir / "sent_valid.csv", per_class)
    for model in MODELS:
        llm = ollama_llm(settings, model)
        for prompt in INSTRUCTIONS:
            col, failed, started = f"{model}|{prompt}", 0, time.perf_counter()
            answers: list[str] = []
            for i in range(0, len(df), BATCH_SIZE):
                batch = df["text"].iloc[i : i + BATCH_SIZE].tolist()
                labels, _ = await label_headlines(llm, batch, "the company's stock", {}, prompt)
                failed += labels is None
                answers += labels or ["neutral"] * len(batch)  # what the app falls back to
            df[col] = answers
            secs = (time.perf_counter() - started) / len(df)
            print(f"{col}: {secs:.2f} s/headline, failed batches {failed}", flush=True)
            df.to_csv(out_dir / "sentiment_answers.csv", index=False)
        unload(settings, model)
    summarize_sentiment(df)


def vote(a: pd.Series, b: pd.Series) -> pd.Series:
    """Both models' labels averaged: agreement keeps the label, positive + negative cancels out."""
    total = a.map(VALUE) + b.map(VALUE)
    return total.map(lambda v: "positive" if v > 0 else "negative" if v < 0 else "neutral")


def summarize_sentiment(df: pd.DataFrame) -> None:
    setups: dict[str, pd.Series] = {c: df[c] for c in df.columns if "|" in c}
    for prompt in INSTRUCTIONS:
        a, b = (df[f"{m}|{prompt}"] for m in MODELS)
        setups[f"both, any opinion|{prompt}"] = vote(a, b)
        setups[f"both, must agree|{prompt}"] = a.where(a == b, "neutral")
    half = len(df) // 2
    rows = []
    for name, pred in setups.items():
        row: dict[str, Any] = {"setup": name}
        for part, idx in (("select", df.index[:half]), ("report", df.index[half:])):
            g, p = df["gold"].loc[idx], pred.loc[idx]
            row[f"{part}_acc"] = accuracy_score(g, p)
            row[f"{part}_f1"] = f1_score(g, p, average="macro")
            calls = p != "neutral"
            row[f"{part}_call_precision"] = float((g[calls] == p[calls]).mean())
            row[f"{part}_opposite"] = float((g.map(VALUE) * p.map(VALUE) == -1).mean())
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("select_f1", ascending=False)
    print(table.round(3).to_string(index=False))
    print("\nCorrelation of each score with the true labels (select / report half):")
    gold = df["gold"].map(VALUE)
    for prompt in INSTRUCTIONS:
        a, b = (df[f"{m}|{prompt}"].map(VALUE) for m in MODELS)
        for name, score in ((MODELS[0], a), (MODELS[1], b), ("average", (a + b) / 2)):
            r = [score.iloc[i].corr(gold.iloc[i]) for i in (slice(half), slice(half, None))]
            print(f"  {name}|{prompt}: {r[0]:.3f} / {r[1]:.3f}")


class RecordingLLM(LLM):
    """Keeps every answer and its latency."""

    def __init__(self, inner: LLM) -> None:
        super().__init__(inner.chat, inner.name, inner.timeout, method=inner.method)
        self.calls: list[dict[str, Any]] = []

    async def structured(self, schema: Any, role: str, instructions: str, payload: Any) -> Any:
        started = time.perf_counter()
        out, error = await super().structured(schema, role, instructions, payload)
        answer = out.model_dump() if out is not None else None
        seconds = round(time.perf_counter() - started, 1)
        self.calls.append({"schema": schema.__name__, "seconds": seconds, "error": error, "answer": answer})
        return out, error


async def run_text(settings: Settings, out_dir: Path, tickers: list[str]) -> None:
    market = MarketDataService(settings)
    features = FeatureService(market)
    registry = ModelRegistry(settings.model_dir, settings.model_reports_dir)
    results = []
    for model in MODELS:
        for ticker in tickers:
            llm = RecordingLLM(ollama_llm(settings, model))
            deps = AgentDeps(settings, market, features, Forecaster(features, registry, settings), llm)
            graph = build_graph(deps, InMemorySaver())
            inputs = {"ticker": ticker, "horizon": "3M", "risk_profile": "moderate"}
            started = time.perf_counter()
            state = await graph.ainvoke(inputs, {"configurable": {"thread_id": f"{model}-{ticker}"}})
            report = state["report"]
            row = {
                "model": model,
                "ticker": ticker,
                "seconds": round(time.perf_counter() - started, 1),
                "llm_seconds": round(sum(c["seconds"] for c in llm.calls), 1),
                "rationale": report["decision"]["rationale_source"],
                "revisions": report["revisions"],
                "narrative": report["narrative_source"],
                "errors": len(report["errors"]),
            }
            print(json.dumps(row), flush=True)
            results.append({**row, "components": report["decision"]["components"],
                            "critique": report["critique"], "error_text": report["errors"],
                            "calls": llm.calls})  # fmt: skip
            (out_dir / "text_answers.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
        unload(settings, model)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("job", choices=["sentiment", "text"])
    parser.add_argument("--per-class", type=int, default=120)
    parser.add_argument("--tickers", nargs="+", default=["AAPL", "JPM", "NVDA", "RELIANCE.NS", "TCS.NS"])
    args = parser.parse_args()
    settings = Settings()
    out_dir = settings.data_dir / "llm_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.job == "sentiment":
        asyncio.run(run_sentiment(settings, out_dir, args.per_class))
    else:
        asyncio.run(run_text(settings, out_dir, args.tickers))


if __name__ == "__main__":
    main()
