"""Analysis runs: one LangGraph run per ticker (bounded concurrency), then the PortfolioAgent.

Live runs are served from memory (GET and SSE). Every run is also written to a SQLite RunStore
(reports as each ticker finishes, events when the run ends), so results survive server restarts
and `latest()` can merge the newest report per ticker across runs. LangGraph checkpoints
(thread id ``<run_id>:<symbol>``) are persisted separately by the checkpointer.

On a serverless host (settings.runs_in_request) work must happen inside a request, and each request
may reach a different server. There, start only stores the run; the first stream request claims it
and does the work, and any other request follows its progress through the shared database.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph

from app.agents.graph import build_graph
from app.agents.llm import LLM, build_llm, build_sentiment_llms
from app.agents.nodes import AgentDeps, FrameStore
from app.agents.portfolio import summarize_portfolio
from app.agents.store import STALE_AFTER, RunStore
from app.config import Settings
from app.data.markets import MarketCode, resolve_ticker
from app.data.provider import DataNotFoundError, ProviderUnavailableError
from app.data.service import MarketDataService
from app.features.service import FeatureService
from app.models.predict import Forecaster
from app.paper.store import open_store
from app.schemas.analysis import (
    AgentEvent,
    AnalysisReport,
    AnalysisRequest,
    AnalysisRunOut,
    LatestReport,
    LatestReportsOut,
    PortfolioSummary,
    RiskProfile,
    RunStatus,
)

log = logging.getLogger(__name__)

HEARTBEAT_SECONDS = 15.0
POLL_SECONDS = 2.0  # how often a run on another server is read from, or saved to, the database


class RunNotFoundError(LookupError):
    pass


@dataclass
class AnalysisRun:
    run_id: str
    request: AnalysisRequest
    symbols: list[str]
    status: RunStatus = "queued"
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    finished_at: datetime | None = None
    events: list[AgentEvent] = field(default_factory=list)
    reports: dict[str, AnalysisReport] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    portfolio: PortfolioSummary | None = None
    changed: asyncio.Condition = field(default_factory=asyncio.Condition)
    task: asyncio.Task[None] | None = None
    saved_at: float = 0.0  # event-loop time of the last save

    def to_record(self) -> dict[str, Any]:
        """JSON-ready row for the RunStore (reports are stored separately, per ticker)."""
        return {
            "run_id": self.run_id,
            "created_at": self.created_at.isoformat(),
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "status": self.status,
            "request": self.request.model_dump(mode="json"),
            "symbols": self.symbols,
            "errors": self.errors,
            "portfolio": self.portfolio.model_dump(mode="json") if self.portfolio else None,
            "events": [e.model_dump(mode="json") for e in self.events],
        }

    @classmethod
    def from_record(cls, rec: dict[str, Any]) -> AnalysisRun:
        return cls(
            run_id=rec["run_id"],
            request=AnalysisRequest.model_validate(rec["request"]),
            symbols=rec["symbols"],
            status=rec["status"],
            created_at=datetime.fromisoformat(rec["created_at"]),
            finished_at=datetime.fromisoformat(rec["finished_at"]) if rec["finished_at"] else None,
            events=[AgentEvent.model_validate(e) for e in rec["events"]],
            reports={k: AnalysisReport.model_validate(v) for k, v in rec["reports"].items()},
            errors=rec["errors"],
            portfolio=PortfolioSummary.model_validate(rec["portfolio"]) if rec["portfolio"] else None,
        )

    def to_out(self) -> AnalysisRunOut:
        return AnalysisRunOut(
            run_id=self.run_id,
            status=self.status,
            created_at=self.created_at,
            finished_at=self.finished_at,
            horizon=self.request.horizon,
            risk_profile=self.request.risk_profile,
            tickers=self.symbols,
            reports=self.reports,
            errors=self.errors,
            portfolio=self.portfolio,
        )


class AnalysisRunManager:
    def __init__(
        self,
        settings: Settings,
        market_data: MarketDataService,
        features: FeatureService,
        forecaster: Forecaster,
        llm: LLM | None = None,
    ) -> None:
        self.settings = settings
        self.market_data = market_data
        self.features = features
        self.forecaster = forecaster
        self._llm = llm  # None: built from settings on first run
        self.frames = FrameStore()
        self.runs: OrderedDict[str, AnalysisRun] = OrderedDict()
        self._graph: CompiledStateGraph[Any] | None = None
        self._deps: AgentDeps | None = None
        self._conn: Any = None  # aiosqlite connection when the sqlite checkpointer is used
        self._ready = asyncio.Lock()
        self.store = RunStore(
            settings.agent_runs_db or settings.database_url or settings.data_dir / "analysis.sqlite"
        )
        interrupted = self.store.mark_interrupted(self._stale_before())
        if interrupted:
            log.warning("marked %d analysis run(s) interrupted by the last shutdown", interrupted)
        if settings.agent_max_runs_stored is not None:
            self.store.prune(settings.agent_max_runs_stored)

    def _stale_before(self) -> datetime | None:
        shared = self.settings.runs_in_request or self.settings.database_url
        return datetime.now(UTC) - STALE_AFTER if shared else None

    # --- setup ----------------------------------------------------------------------------

    async def _ensure_ready(self) -> tuple[CompiledStateGraph[Any], AgentDeps]:
        async with self._ready:
            if self._graph is None or self._deps is None:
                llm = self._llm or await build_llm(self.settings)
                models = [llm] if self._llm else await build_sentiment_llms(self.settings, llm)
                self._deps = AgentDeps(
                    self.settings,
                    self.market_data,
                    self.features,
                    self.forecaster,
                    llm,
                    self.frames,
                    models,
                    report_llms=models if self.settings.report_best_of_models else [],
                    saved_scores=self._saved_scores,
                    saved_report=self.store.latest_written,
                )
                self._graph = build_graph(self._deps, await self._checkpointer())
            return self._graph, self._deps

    def _saved_scores(self, symbol: str) -> dict[str, float]:
        """Headline scores the daily job stored for this stock."""
        store = open_store(self.settings)
        try:
            return store.headline_scores(symbol)
        finally:
            store.close()

    async def _checkpointer(self) -> BaseCheckpointSaver[Any]:
        if self.settings.agent_checkpointer == "memory":
            return InMemorySaver()
        import aiosqlite
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        path = self.settings.agent_checkpoint_path or self.settings.data_dir / "checkpoints.sqlite"
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(str(path))
        saver = AsyncSqliteSaver(self._conn)
        await saver.setup()
        return saver

    async def aclose(self) -> None:
        for run in self.runs.values():
            if run.task is not None and not run.task.done():
                run.task.cancel()
        if self._conn is not None:
            await self._conn.close()
            self._conn = None
        self.store.close()

    # --- runs -----------------------------------------------------------------------------

    async def start(self, request: AnalysisRequest) -> AnalysisRun:
        """Validate tickers (raises InvalidTickerError) and start (or, serverless, queue) the run."""
        symbols = list(dict.fromkeys(resolve_ticker(t, request.market).symbol for t in request.tickers))
        run = AnalysisRun(run_id=uuid.uuid4().hex, request=request, symbols=symbols)
        if self.settings.runs_in_request:
            await asyncio.to_thread(self.store.save_run, run.to_record())
        else:
            self._launch(run)
        return run

    async def analyze(self, symbol: str, risk_profile: RiskProfile, seconds: float) -> bool:
        """Analyze and save one stock now, or join a run already on it. False if not done in time."""
        run = next((r for r in self.runs.values() if symbol in r.symbols and r.finished_at is None), None)
        if run is None:
            request = AnalysisRequest(tickers=[symbol], risk_profile=risk_profile)
            run = AnalysisRun(run_id=uuid.uuid4().hex, request=request, symbols=[symbol])
            self._launch(run)
        if run.task is not None:
            await asyncio.wait({run.task}, timeout=seconds)
        return symbol in run.reports

    def _launch(self, run: AnalysisRun) -> None:
        self.runs[run.run_id] = run
        self._prune()
        run.task = asyncio.create_task(self._execute(run), name=f"analysis-{run.run_id}")

    async def get(self, run_id: str) -> AnalysisRun:
        """A live run from memory, or a finished one from the store (e.g. after a restart)."""
        run = self.runs.get(run_id)
        if run is not None:
            return run
        record = await asyncio.to_thread(self.store.load_run, run_id)
        if record is None:
            raise RunNotFoundError(f"No analysis run {run_id}")
        return AnalysisRun.from_record(record)

    async def latest(self, tickers: list[str], market: MarketCode | None = None) -> LatestReportsOut:
        """Newest stored report per ticker across all runs, plus ranking / correlation over them."""
        resolved = {t: resolve_ticker(t, market).symbol for t in tickers}
        symbols = list(dict.fromkeys(resolved.values()))
        rows = await asyncio.to_thread(self.store.latest_reports, symbols)
        latest = {
            sym: LatestReport(
                run_id=run_id,
                analyzed_at=datetime.fromisoformat(at),
                report=AnalysisReport.model_validate(report),
            )
            for sym, (run_id, at, report) in rows.items()
        }
        portfolio = None
        if len(latest) >= 2:
            reports = {sym: item.report for sym, item in latest.items()}
            portfolio = summarize_portfolio(reports, await self._closes(list(reports)))
        return LatestReportsOut(
            reports=latest,
            symbols=resolved,
            missing=[s for s in symbols if s not in latest],
            portfolio=portfolio,
        )

    async def _closes(self, symbols: list[str]) -> dict[str, Any]:
        """One year of closes per symbol for the correlation matrix (cached history; failures skipped)."""
        out: dict[str, Any] = {}
        for sym in symbols:
            try:
                hist = await self.market_data.get_history(sym, "1y", "1d")
            except (DataNotFoundError, ProviderUnavailableError):
                continue
            out[sym] = hist.series.frame["close"]
        return out

    async def _save(self, run: AnalysisRun) -> None:
        run.saved_at = asyncio.get_running_loop().time()
        try:
            await asyncio.to_thread(self.store.save_run, run.to_record())
        except Exception:  # storage trouble must not break a live run
            log.exception("could not save analysis run %s", run.run_id)

    def _prune(self) -> None:
        finished = [rid for rid, r in self.runs.items() if r.finished_at is not None]
        while len(self.runs) > self.settings.agent_max_runs_kept and finished:
            self.runs.pop(finished.pop(0), None)

    async def _emit(
        self,
        run: AnalysisRun,
        type_: str,
        ticker: str | None = None,
        node: str | None = None,
        payload: dict[str, Any] | None = None,
        finish: bool = False,
    ) -> None:
        async with run.changed:
            run.events.append(
                AgentEvent(
                    seq=len(run.events),
                    run_id=run.run_id,
                    type=type_,
                    ticker=ticker,
                    node=node,
                    ts=datetime.now(UTC),
                    payload=payload or {},
                )
            )
            if finish:  # set together with the final event so streams never miss it
                run.finished_at = datetime.now(UTC)
            run.changed.notify_all()
        due = asyncio.get_running_loop().time() - run.saved_at >= POLL_SECONDS
        if self.settings.runs_in_request and due and not finish:
            await self._save(run)  # so requests on other servers can follow along

    async def _execute(self, run: AnalysisRun) -> None:
        await self._save(run)  # a row exists from the start, so a restart can mark it interrupted
        try:
            graph, deps = await self._ensure_ready()
            run.status = "running"
            await self._emit(
                run,
                "run_started",
                payload={
                    "tickers": run.symbols,
                    "horizon": run.request.horizon,
                    "risk_profile": run.request.risk_profile,
                    "llm": deps.llm.name,
                    "llm_note": deps.llm.reason or None,
                },
            )
            slots = asyncio.Semaphore(self.settings.agent_max_concurrency)

            async def one(symbol: str) -> None:
                async with slots:
                    await self._run_ticker(run, graph, symbol)

            await asyncio.gather(*(one(s) for s in run.symbols))
            if len(run.reports) >= 2:
                closes = {}
                for sym, rep in run.reports.items():
                    hit = self.frames.get(rep.data.prices_ref)
                    if hit is not None:
                        closes[sym] = hit.frame["close"]
                run.portfolio = summarize_portfolio(run.reports, closes)
                await self._emit(run, "portfolio", payload=run.portfolio.model_dump(mode="json"))
            run.status = "completed" if run.reports else "failed"
        except asyncio.CancelledError:
            run.status = "failed"
            run.errors["_run"] = "cancelled"
            raise
        except Exception as exc:
            log.exception("analysis run %s failed", run.run_id)
            run.status = "failed"
            run.errors["_run"] = f"{type(exc).__name__}: {exc}"
        finally:
            await self._emit(
                run,
                "final",
                payload={"status": run.status, "errors": run.errors, "completed": sorted(run.reports)},
                finish=True,
            )
            await self._save(run)

    async def _run_ticker(self, run: AnalysisRun, graph: CompiledStateGraph[Any], symbol: str) -> None:
        config: Any = {"configurable": {"thread_id": f"{run.run_id}:{symbol}"}}
        inputs = {
            "ticker": symbol,
            "market": run.request.market.value if run.request.market else None,
            "horizon": run.request.horizon,
            "risk_profile": run.request.risk_profile,
            "revisions": 0,
        }
        try:
            async for chunk in graph.astream(inputs, config, stream_mode="custom"):
                event = dict(chunk)
                type_, node = event.pop("type", "custom"), event.pop("node", None)
                await self._emit(run, type_, ticker=symbol, node=node, payload=event)
            values = (await graph.aget_state(config)).values
        except Exception as exc:
            log.exception("analysis of %s failed", symbol)
            run.errors[symbol] = f"{type(exc).__name__}: {exc}"
            await self._emit(run, "ticker_failed", ticker=symbol, payload={"error": run.errors[symbol]})
            return
        if values.get("aborted") or not values.get("report"):
            run.errors[symbol] = values.get("aborted") or "; ".join(values.get("errors", [])) or "no report"
            await self._emit(run, "ticker_failed", ticker=symbol, payload={"error": run.errors[symbol]})
            return
        report = AnalysisReport.model_validate(values["report"])
        run.reports[symbol] = report
        try:  # saved now, so a finished ticker survives even if the server stops mid-run
            await asyncio.to_thread(
                self.store.save_report,
                run.run_id,
                symbol,
                datetime.now(UTC).isoformat(),
                report.model_dump(mode="json"),
            )
        except Exception:
            log.exception("could not save the %s report of run %s", symbol, run.run_id)
        await self._emit(
            run,
            "ticker_finished",
            ticker=symbol,
            payload={
                "action": report.action,
                "confidence": report.confidence,
                "score": report.score,
                "headline": report.headline,
            },
        )

    async def stream(self, run_id: str, after: int = -1) -> AsyncIterator[AgentEvent | None]:
        """Events with seq > `after`, live until the run finishes. Yields None as a heartbeat."""
        run = await self.get(run_id)
        if self.settings.runs_in_request and run.finished_at is None and run_id not in self.runs:
            if await asyncio.to_thread(self.store.claim, run_id):
                run.status = "running"
                self._launch(run)
            else:
                async for event in self._follow(run_id, after):
                    yield event
                return
        i = after + 1
        while True:
            while i < len(run.events):
                yield run.events[i]
                i += 1
            if run.finished_at is not None and i >= len(run.events):
                return
            heartbeat = False
            async with run.changed:
                if i >= len(run.events) and run.finished_at is None:
                    try:
                        await asyncio.wait_for(run.changed.wait(), HEARTBEAT_SECONDS)
                    except TimeoutError:
                        heartbeat = True
            if heartbeat:
                yield None

    async def _follow(self, run_id: str, after: int) -> AsyncIterator[AgentEvent | None]:
        """Events of a run that another server is working on, read from the database."""
        while True:
            await asyncio.to_thread(self.store.mark_interrupted, self._stale_before())
            run = await self.get(run_id)
            for event in run.events[after + 1 :]:
                yield event
                after = event.seq
            if run.finished_at is not None:
                return
            yield None
            await asyncio.sleep(POLL_SECONDS)
