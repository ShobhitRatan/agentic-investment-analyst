import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.agents.llm import LLM
from app.main import create_app

from .agent_helpers import make_market_service, make_settings


def client_for(tmp_path: Path, **overrides: Any) -> TestClient:
    settings = make_settings(tmp_path, **overrides)
    return TestClient(create_app(settings, make_market_service(settings), LLM(None, "none")))


def read_events(client: TestClient, url: str, headers: dict[str, str] | None = None) -> list[dict[str, Any]]:
    """Consume an SSE stream until the server closes it (after the `final` event)."""
    events: list[dict[str, Any]] = []
    with client.stream("GET", url, headers=headers or {}) as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        for line in r.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[len("data: ") :]))
    return events


def test_analysis_run_streams_events_and_returns_reports(tmp_path: Path) -> None:
    # sqlite checkpointer here, to exercise the default production path
    with client_for(tmp_path, agent_checkpointer="sqlite") as client:
        r = client.post("/api/analysis", json={"tickers": ["AAPL", "RELIANCE.NS"], "horizon": "1M"})
        assert r.status_code == 202, r.text
        started = r.json()
        assert started["tickers"] == ["AAPL", "RELIANCE.NS"]

        events = read_events(client, started["stream_url"])
        types = [e["type"] for e in events]
        assert types[0] == "run_started" and types[-1] == "final"
        assert events[0]["payload"]["llm"] == "none"
        assert [e["seq"] for e in events] == list(range(len(events)))
        assert types.count("ticker_finished") == 2 and "portfolio" in types
        assert {e["ticker"] for e in events if e["type"] == "node_finished"} == {"AAPL", "RELIANCE.NS"}
        assert events[-1]["payload"]["status"] == "completed"

        body = client.get(started["result_url"]).json()
        assert body["status"] == "completed" and body["finished_at"] is not None
        assert set(body["reports"]) == {"AAPL", "RELIANCE.NS"}
        rel = body["reports"]["RELIANCE.NS"]
        assert rel["currency"] == "INR" and rel["currency_symbol"] == "\u20b9" and rel["horizon"] == "1M"
        assert rel["risk"]["stop_loss"] is not None and rel["narrative"]
        ranking = body["portfolio"]["ranking"]
        assert [x["rank"] for x in ranking] == [1, 2] and ranking[0]["score"] >= ranking[1]["score"]
        assert body["portfolio"]["correlation"]["AAPL"]["AAPL"] == 1.0
        assert any("currency risk" in n for n in body["portfolio"]["notes"])
        assert "Not investment advice" in body["disclaimer"]

        # reconnecting with Last-Event-ID replays only newer events
        resumed = read_events(client, started["stream_url"], {"Last-Event-ID": "3"})
        assert resumed[0]["seq"] == 4 and resumed[-1]["type"] == "final"
    assert (tmp_path / "data" / "checkpoints.sqlite").exists()


def test_failed_ticker_is_reported_and_the_rest_complete(tmp_path: Path) -> None:
    with client_for(tmp_path) as client:
        run = client.post("/api/analysis", json={"tickers": ["AAPL", "ZZZZ"]}).json()
        events = read_events(client, run["stream_url"])
        failed = [e for e in events if e["type"] == "ticker_failed"]
        assert [e["ticker"] for e in failed] == ["ZZZZ"]
        body = client.get(run["result_url"]).json()
        assert body["status"] == "completed" and list(body["reports"]) == ["AAPL"]
        assert "No fixture for ZZZZ" in body["errors"]["ZZZZ"]
        assert body["portfolio"] is None  # ranking needs at least two reports


def test_analysis_validation_and_not_found(tmp_path: Path) -> None:
    with client_for(tmp_path, analysis_max_tickers=2) as client:
        assert client.post("/api/analysis", json={"tickers": []}).status_code == 422
        assert client.post("/api/analysis", json={"tickers": ["A", "B", "C"]}).status_code == 422
        assert client.post("/api/analysis", json={"tickers": ["not a ticker!"]}).status_code == 422
        assert (
            client.post("/api/analysis", json={"tickers": ["AAPL"], "risk_profile": "yolo"}).status_code
            == 422
        )
        assert client.get("/api/analysis/nope").status_code == 404
        assert client.get("/api/analysis/nope/stream").status_code == 404


def test_fundamentals_and_news_endpoints(tmp_path: Path) -> None:
    with client_for(tmp_path) as client:
        f = client.get("/api/market/TCS.NS/fundamentals")
        assert f.status_code == 200 and f.json()["quote_type"] == "EQUITY"
        n = client.get("/api/market/AAPL/news").json()
        assert n["symbol"] == "AAPL" and len(n["items"]) == 3
    settings = make_settings(tmp_path)
    plain = TestClient(create_app(settings, make_market_service(settings, rich=False), LLM(None, "none")))
    assert plain.get("/api/market/AAPL/fundamentals").status_code == 501


def run_to_end(client: TestClient, tickers: list[str]) -> dict[str, Any]:
    started = client.post("/api/analysis", json={"tickers": tickers}).json()
    read_events(client, started["stream_url"])
    return started


def test_results_survive_a_server_restart(tmp_path: Path) -> None:
    with client_for(tmp_path) as client:
        run = run_to_end(client, ["AAPL"])
    # a new app on the same data dir = a restarted server (e.g. uvicorn --reload)
    with client_for(tmp_path) as client:
        body = client.get(run["result_url"]).json()
        assert body["status"] == "completed" and list(body["reports"]) == ["AAPL"]
        events = read_events(client, run["stream_url"])  # finished runs replay their stored events
        assert events[0]["type"] == "run_started" and events[-1]["type"] == "final"
        assert any(e["type"] == "node_finished" and e["node"] == "report" for e in events)


def test_run_in_progress_at_shutdown_is_marked_interrupted(tmp_path: Path) -> None:
    from app.agents.store import RunStore

    store = RunStore(tmp_path / "data" / "analysis.sqlite")
    store.save_run(
        {
            "run_id": "r-old",
            "created_at": "2026-12-05T10:00:00+00:00",
            "finished_at": None,
            "status": "running",
            "request": {"tickers": ["AAPL"], "horizon": "3M", "risk_profile": "moderate", "market": None},
            "symbols": ["AAPL"],
            "errors": {},
            "portfolio": None,
            "events": [],
        }
    )
    store.close()
    with client_for(tmp_path) as client:
        body = client.get("/api/analysis/r-old").json()
        assert body["status"] == "failed" and "interrupted" in body["errors"]["_run"]
        assert read_events(client, "/api/analysis/r-old/stream") == []  # ends instead of hanging


def test_single_ticker_runs_do_not_overwrite_other_results(tmp_path: Path) -> None:
    with client_for(tmp_path) as client:
        first = run_to_end(client, ["AAPL", "RELIANCE.NS"])
        second = run_to_end(client, ["AAPL"])  # re-analyze one ticker only
        r = client.get("/api/analysis/latest", params={"tickers": ["AAPL", "RELIANCE.NS", "TCS.BO"]})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["reports"]["AAPL"]["run_id"] == second["run_id"]  # newest wins
        assert body["reports"]["RELIANCE.NS"]["run_id"] == first["run_id"]  # untouched
        assert body["missing"] == ["TCS.BO"]
        assert [x["symbol"] for x in body["portfolio"]["ranking"]] != []
        assert body["portfolio"]["correlation"]["AAPL"]["RELIANCE.NS"] is not None
        assert client.get("/api/analysis/latest", params={"tickers": ["not a ticker!"]}).status_code == 422


def test_bare_indian_symbol_finds_its_report(tmp_path: Path) -> None:
    # Regression: a watchlist entry "RELIANCE" (market IN) is analyzed as RELIANCE.NS; the client
    # must be able to map what the user typed to the stored report.
    with client_for(tmp_path) as client:
        started = client.post("/api/analysis", json={"tickers": ["RELIANCE"], "market": "IN"}).json()
        assert started["tickers"] == ["RELIANCE.NS"]
        read_events(client, started["stream_url"])
        body = client.get("/api/analysis/latest", params={"tickers": ["RELIANCE"], "market": "IN"}).json()
        assert body["symbols"] == {"RELIANCE": "RELIANCE.NS"}
        assert body["reports"][body["symbols"]["RELIANCE"]]["run_id"] == started["run_id"]
        assert body["missing"] == []


def test_prune_keeps_each_tickers_latest_report(tmp_path: Path) -> None:
    from app.agents.store import RunStore

    store = RunStore(tmp_path / "runs.sqlite")
    for i, sym in enumerate(["AAPL", "MSFT", "MSFT"]):
        rid = f"r{i}"
        at = f"2026-12-0{i + 1}T00:00:00+00:00"
        store.save_run(
            {
                "run_id": rid,
                "created_at": at,
                "finished_at": at,
                "status": "completed",
                "request": {},
                "symbols": [sym],
                "errors": {},
                "portfolio": None,
                "events": [],
            }
        )
        store.save_report(rid, sym, at, {"symbol": sym, "i": i})
    store.prune(keep_runs=1)
    assert store.load_run("r0") is not None  # oldest run, but AAPL's only (latest) report
    assert store.load_run("r1") is None  # superseded MSFT report: pruned
    assert {k: v[0] for k, v in store.latest_reports(["AAPL", "MSFT"]).items()} == {
        "AAPL": "r0",
        "MSFT": "r2",
    }
    store.close()


def test_serverless_run_is_done_by_the_first_stream_and_followed_by_others(tmp_path: Path) -> None:
    # Two apps on one database stand in for two serverless instances.
    with client_for(tmp_path, runs_in_request=True) as a, client_for(tmp_path, runs_in_request=True) as b:
        started = a.post("/api/analysis", json={"tickers": ["AAPL"]}).json()
        assert b.get(started["result_url"]).json()["status"] == "queued"
        first = read_events(b, started["stream_url"])  # b claims it and does the work
        assert first[0]["type"] == "run_started" and first[-1]["type"] == "final"
        assert read_events(a, started["stream_url"]) == first  # a reads the stored events
        assert read_events(a, started["stream_url"], {"Last-Event-ID": "3"}) == first[4:]
        assert a.get(started["result_url"]).json()["status"] == "completed"


def test_starting_another_instance_leaves_live_runs_alone(tmp_path: Path) -> None:
    from datetime import UTC, datetime, timedelta

    from app.agents.store import STALE_AFTER, RunStore

    store = RunStore(tmp_path / "runs.sqlite")
    now = datetime.now(UTC)
    for rid, age in (("live", timedelta(minutes=1)), ("dead", timedelta(minutes=30))):
        row = dict.fromkeys(("finished_at", "portfolio")) | {"request": {}, "symbols": [], "errors": {}}
        row |= {"run_id": rid, "created_at": (now - age).isoformat(), "status": "queued", "events": []}
        store.save_run(row)
    assert store.mark_interrupted(now - STALE_AFTER) == 1
    assert store.claim("live") and not store.claim("live")  # one winner
    assert not store.claim("dead")
    store.close()
