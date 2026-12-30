"""Share the monthly retrained agents between the computers that run the daily job.

A trained agent is saved on the computer that trained it, but the track record is shared: every computer
that records decisions needs the same agents. They are copied through the shared database as plain
number arrays, never as pickled objects, because loading a pickle can run any code it contains.
"""

from __future__ import annotations

import io
import json
import logging
import re
import sys
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

from app.allocator.live import ALLOCATOR, DAILY_FILE
from app.allocator.policy import AllocatorPolicy, StateScaler
from app.backtest.service import PPO, PPO_POSITIONS_FILE
from app.models.registry import ModelRegistry
from app.paper.store import PaperStore
from app.rl.data import Scaler
from app.rl.policy import Layers, SizingPolicy
from app.rl.simulator import Economics

log = logging.getLogger(__name__)
FRAME_FILES = {PPO: PPO_POSITIONS_FILE, ALLOCATOR: DAILY_FILE}
VERSION = re.compile(r"\d{8}T\d{12}")  # versions become folder names, so nothing else is accepted
CLAIM_HOURS = 20  # a training that failed is tried again on the next day


def pack(model: SizingPolicy | AllocatorPolicy) -> bytes:
    arrays = {"mean": model.scaler.mean, "std": model.scaler.std}
    for n, network in enumerate(model.networks):
        for i, (weights, bias) in enumerate(network):
            arrays[f"w_{n}_{i}"], arrays[f"b_{n}_{i}"] = weights, bias
    if isinstance(model, SizingPolicy):
        e = model.econ
        arrays["econ"] = np.array([e.round_trip_cost_bps, e.risk_free, e.risk_aversion, e.reward_scale])
    out = io.BytesIO()
    np.savez_compressed(out, allow_pickle=False, **arrays)
    return out.getvalue()


def unpack(name: str, data: bytes) -> SizingPolicy | AllocatorPolicy:
    with np.load(io.BytesIO(data), allow_pickle=False) as f:
        arrays = dict(f)
    networks: list[Layers] = []
    while f"w_{len(networks)}_0" in arrays:
        n = len(networks)
        layers: Layers = []
        while f"w_{n}_{len(layers)}" in arrays:
            layers.append((arrays[f"w_{n}_{len(layers)}"], arrays[f"b_{n}_{len(layers)}"]))
        networks.append(layers)
    if not networks:
        raise ValueError("no networks in the shared model")
    if name == PPO:
        econ = Economics(*(float(x) for x in arrays["econ"]))
        return SizingPolicy(networks, Scaler(arrays["mean"], arrays["std"]), econ)
    return AllocatorPolicy(networks, StateScaler(arrays["mean"], arrays["std"]))


def _upload(store: PaperStore, registry: ModelRegistry, market: str, name: str, version: str) -> None:
    model, _ = registry.load(market, name, version)
    frame = registry.file(market, name, version, FRAME_FILES[name])
    store.execute(
        "INSERT INTO shared_models VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
        market, name, version, int(registry.current_version(market, name) == version), pack(model),
        json.dumps(registry.record(market, name, version)), frame.read_bytes() if frame.exists() else None,
    )  # fmt: skip


def _download(store: PaperStore, registry: ModelRegistry, market: str, name: str, version: str) -> None:
    row: dict[str, Any] = store.query(
        "SELECT * FROM shared_models WHERE market = ? AND name = ? AND version = ?", market, name, version
    )[0]
    files = {} if row["frame"] is None else {FRAME_FILES[name]: bytes(row["frame"])}
    model = unpack(name, bytes(row["weights"]))
    registry.restore(market, name, version, model, json.loads(row["metrics"]), files)


def sync_models(store: PaperStore, registry: ModelRegistry, market: str) -> str | None:
    """Fetch agents trained elsewhere and share this computer's newest and active ones."""
    fetched, shared = 0, 0
    active = {a["version"] for a in store.agents(market)}
    for name in FRAME_FILES:
        rows = store.query(
            "SELECT version, promoted FROM shared_models WHERE market = ? AND name = ? ORDER BY version",
            market, name,
        )  # fmt: skip
        known = [r["version"] for r in rows if VERSION.fullmatch(r["version"])]
        for version in known:
            if not registry.has(market, name, version):
                _download(store, registry, market, name, version)
                fetched += 1
        promoted = [r["version"] for r in rows if r["promoted"] and r["version"] in known]
        if promoted and promoted[-1] > (registry.current_version(market, name) or ""):
            registry.promote(market, name, promoted[-1])
        mine = {registry.latest_version(market, name), registry.current_version(market, name)}
        for version in sorted(v for v in (mine | (active if name == PPO else set())) if v):
            if version not in known and registry.has(market, name, version):
                _upload(store, registry, market, name, version)
                shared += 1
    parts = [f"{fetched} agents fetched"] * bool(fetched) + [f"{shared} agents shared"] * bool(shared)
    return ", ".join(parts) or None


def claim_training(store: PaperStore, market: str, name: str, now: datetime | None = None) -> bool:
    """True for only one computer at a time, so the same agent is not trained twice."""
    now = now or datetime.now(UTC)
    changed = store.execute(
        "INSERT INTO training_claims VALUES (?, ?, ?, ?) ON CONFLICT (market, name) DO UPDATE "
        "SET claimed_at = excluded.claimed_at, computer = excluded.computer "
        "WHERE training_claims.claimed_at < ?",
        market, name, now.isoformat(timespec="seconds"), sys.platform,
        (now - timedelta(hours=CLAIM_HOURS)).isoformat(timespec="seconds"),
    )  # fmt: skip
    return changed == 1
