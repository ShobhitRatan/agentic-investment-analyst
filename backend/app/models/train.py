"""Train, validate and (if good enough) promote the models for one market.

    python -m app.models.train --market US
    python -m app.models.train --market IN --tickers RELIANCE.NS TCS.NS INFY.NS
    python -m app.models.train --market US --no-promote      # evaluate only
    python -m app.models.train --market US --default-params  # ignore tuned hyperparameters

Steps: load features -> build panel -> walk-forward evaluation (purged) -> fit final models
on all data -> save with metrics -> promote only if the out-of-sample metrics pass the gate.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from app.backtest.evaluation import evaluate_ml_backtest
from app.config import Settings, get_settings
from app.data.markets import PROFILES, MarketCode
from app.data.service import MarketDataService
from app.features.service import FeatureService
from app.models.dataset import Panel, build_panel
from app.models.growth_model import fit_growth_model, growth_metrics
from app.models.labels import CLASSES, GROWTH_HORIZONS
from app.models.registry import OOS_PREDICTIONS_FILE, ModelNotFoundError, ModelRegistry
from app.models.signal_model import fit_signal_model, signal_metrics
from app.models.validation import walk_forward_splits
from app.models.vol_outlook import (
    build_outlook_data,
    evaluate_vol_outlook,
    fit_vol_outlook,
    vol_outlook_gate,
)
from app.models.volatility_model import evaluate_garch
from app.schemas.market import Period

log = logging.getLogger(__name__)

TUNABLE_MODELS = ("signal", "growth", "vol_outlook")


@dataclass
class TrainingConfig:
    horizon: int = 21
    vol_multiple: float = 0.5
    n_splits: int = 5
    min_train: int = 252
    signal_params: dict[str, Any] = field(default_factory=dict)
    growth_params: dict[str, Any] = field(default_factory=dict)
    vol_outlook_params: dict[str, Any] = field(default_factory=dict)
    growth_min_rows: int = 500
    garch_eval_tickers: int = 5

    @classmethod
    def from_settings(cls, s: Settings) -> TrainingConfig:
        return cls(
            horizon=s.signal_horizon_days,
            vol_multiple=s.label_vol_multiple,
            n_splits=s.walk_forward_splits,
        )


# --- tuned hyperparameters --------------------------------------------------------------


def tuned_params_path(tuning_dir: Path, market: str, model: str) -> Path:
    return tuning_dir / f"{market}_{model}_params.json"


def load_tuned_params(tuning_dir: Path, market: str) -> dict[str, dict[str, Any]]:
    """Parameters from app.models.tune, only for models where they beat the defaults on holdout."""
    out: dict[str, dict[str, Any]] = {}
    for model in TUNABLE_MODELS:
        path = tuned_params_path(tuning_dir, market, model)
        if path.exists():
            result = json.loads(path.read_text(encoding="utf-8"))
            if result["adopted"]:
                out[model] = result["params"]
    return out


# --- walk-forward evaluation ------------------------------------------------------------


def evaluate_signal(panel: Panel, cfg: TrainingConfig) -> tuple[dict[str, Any], pd.DataFrame]:
    """Walk-forward metrics, plus out-of-sample probabilities for *every* test row.

    Metrics use labeled rows only; the probability frame also covers the final rows whose
    future is not known yet, so the backtester can trade the whole test period.
    """
    dates, labeled = panel.dates, panel.y_signal.notna()
    folds = walk_forward_splits(panel.unique_dates, cfg.n_splits, cfg.horizon, min_train=cfg.min_train)
    probs, priors, per_fold, all_probs = [], [], [], []
    for fold in folds:
        train = dates.isin(fold.train_dates) & labeled
        in_test = dates.isin(fold.test_dates)
        test = in_test & labeled
        if not train.any() or not test.any():
            continue
        model = fit_signal_model(panel.X[train], panel.y_signal[train], cfg.horizon, cfg.signal_params)
        p_full = model.predict_proba(panel.X[in_test])
        all_probs.append(p_full)
        p = p_full.loc[panel.X[test].index]
        prior = pd.DataFrame([model.class_prior] * len(p), index=p.index).reindex(
            columns=list(CLASSES), fill_value=0.0
        )
        m = signal_metrics(panel.y_signal[test], p, panel.fwd_signal_return[test], prior)
        per_fold.append(
            {
                "test_start": fold.test_dates[0].date(),
                "test_end": fold.test_dates[-1].date(),
                **{k: m[k] for k in ("n", "brier_skill", "balanced_accuracy", "buy_edge")},
            }
        )
        probs.append(p)
        priors.append(prior)
    if not probs:
        return {"n": 0, "folds": []}, pd.DataFrame(columns=list(CLASSES))
    p_all = pd.concat(probs)
    idx = p_all.index
    overall = signal_metrics(
        panel.y_signal.loc[idx], p_all, panel.fwd_signal_return.loc[idx], pd.concat(priors)
    )
    return {**overall, "folds": per_fold}, pd.concat(all_probs).sort_index()


def evaluate_growth(panel: Panel, cfg: TrainingConfig) -> dict[str, Any]:
    dates = panel.dates
    results: dict[str, Any] = {}
    for h in GROWTH_HORIZONS:
        y = panel.y_growth[h]
        labeled = y.notna()
        folds = walk_forward_splits(panel.unique_dates, cfg.n_splits, h, min_train=cfg.min_train)
        fold_metrics = []
        for fold in folds:
            train = dates.isin(fold.train_dates) & labeled
            test = dates.isin(fold.test_dates) & labeled
            if train.sum() < cfg.growth_min_rows or not test.any():
                continue
            model = fit_growth_model(
                panel.X[train], {h: y[train]}, cfg.growth_params, min_rows=cfg.growth_min_rows
            )
            pred = model.predict(panel.X[test])[h]
            fold_metrics.append(growth_metrics(y[test], pred, y[train]))
        if fold_metrics:
            weights = np.array([m["n"] for m in fold_metrics])
            results[str(h)] = {
                k: float(np.average([m[k] for m in fold_metrics], weights=weights))
                for k in fold_metrics[0]
                if k != "n"
            } | {"n": float(weights.sum()), "folds": float(len(fold_metrics))}
    return results


# --- promotion gates --------------------------------------------------------------------


def positive_folds(folds: list[dict[str, Any]]) -> int:
    """Walk-forward periods where the model beat base rates AND its buy calls beat the average.

    A period with no buy calls (buy edge missing / NaN) does not count as positive.
    """

    def positive(value: Any) -> bool:
        try:
            v = float(value)
        except (TypeError, ValueError):
            return False
        return math.isfinite(v) and v > 0

    return sum(1 for f in folds if positive(f.get("brier_skill")) and positive(f.get("buy_edge")))


def signal_gate(metrics: dict[str, Any], current: dict[str, Any] | None) -> tuple[bool, str]:
    if metrics.get("n", 0) == 0:
        return False, "no out-of-sample predictions"
    if metrics["brier_skill"] <= 0:
        return False, f"probabilities no better than base rates (Brier skill {metrics['brier_skill']:.4f})"
    if metrics["buy_edge"] <= 0:
        return False, f"buy calls did not beat the average return (edge {metrics['buy_edge']:.4f})"
    folds = metrics.get("folds")
    if folds is not None:
        ok_folds = positive_folds(folds)
        if ok_folds * 2 <= len(folds):
            return False, (
                f"edge is not consistent: only {ok_folds} of {len(folds)} walk-forward periods have "
                "positive Brier skill and buy edge (need a majority)"
            )
    bt = metrics.get("backtest")
    if bt is not None:
        if not bt.get("tickers"):
            return False, "no out-of-sample backtest could be run"
        if bt["ml_sharpe_mean"] <= bt["bh_sharpe_mean"]:
            return False, (
                f"after {bt['cost_bps']:g} bps costs the strategy's Sharpe {bt['ml_sharpe_mean']:.2f} "
                f"does not beat buy-and-hold {bt['bh_sharpe_mean']:.2f}"
            )
    if current and current.get("brier_skill", -1) > metrics["brier_skill"] + 0.005:
        return False, "current promoted model has better out-of-sample Brier skill"
    return True, "passed"


def growth_gate(metrics: dict[str, Any]) -> tuple[bool, str]:
    m = metrics.get(str(GROWTH_HORIZONS[0]))
    if not m:
        return False, "no out-of-sample predictions for the 1-month horizon"
    if m["pinball_skill_mean"] <= 0:
        return False, f"quantiles no better than historical base rates ({m['pinball_skill_mean']:.4f})"
    if not 0.65 <= m["coverage_10_90"] <= 0.95:
        return False, f"10-90 band coverage {m['coverage_10_90']:.2f} is badly calibrated (want ~0.80)"
    return True, "passed"


# --- main entry -------------------------------------------------------------------------


def train_market(
    market: MarketCode,
    frames: Mapping[str, pd.DataFrame],
    registry: ModelRegistry,
    cfg: TrainingConfig,
    promote: bool = True,
) -> dict[str, Any]:
    panel = build_panel(frames, cfg.horizon, cfg.vol_multiple)
    meta = {
        "tickers": sorted(frames),
        "rows": len(panel.X),
        "start": panel.unique_dates[0].date(),
        "end": panel.unique_dates[-1].date(),
        "horizon": cfg.horizon,
        "vol_multiple": cfg.vol_multiple,
        "features": list(panel.X.columns),
        # overrides on top of each model's defaults (empty = defaults)
        "params": {
            "signal": cfg.signal_params,
            "growth": cfg.growth_params,
            "vol_outlook": cfg.vol_outlook_params,
        },
    }
    report: dict[str, Any] = {"market": market.value, **meta}

    # Signal classifier
    log.info("[%s] walk-forward: signal", market)
    sig_eval, oos_probs = evaluate_signal(panel, cfg)
    if len(oos_probs):
        log.info("[%s] out-of-sample backtest: ml_signal vs buy-and-hold", market)
        sig_eval["backtest"] = evaluate_ml_backtest(oos_probs, frames, PROFILES[market])
    labeled = panel.y_signal.notna()
    signal = fit_signal_model(panel.X[labeled], panel.y_signal[labeled], cfg.horizon, cfg.signal_params)
    sig_version = registry.save(market, "signal", signal, sig_eval, meta)
    if len(oos_probs):
        registry.save_frame(market, "signal", sig_version, OOS_PREDICTIONS_FILE, oos_probs)
    try:
        current = registry.record(market, "signal")["metrics"]
    except ModelNotFoundError:
        current = None
    ok, reason = signal_gate(sig_eval, current)
    if ok and promote:
        registry.promote(market, "signal", sig_version)
    elif promote and current is not None and "backtest" not in current:
        # The promoted model predates the net-of-cost backtest gate and this run shows the
        # signal does not pass it: stop serving the unverified model.
        registry.demote(market, "signal")
        reason += "; previously promoted model (never backtested) was demoted"
    report["signal"] = {
        "version": sig_version,
        "promoted": ok and promote,
        "gate": reason,
        "metrics": sig_eval,
    }

    # Growth projector
    log.info("[%s] walk-forward: growth", market)
    gr_eval = evaluate_growth(panel, cfg)
    growth = fit_growth_model(panel.X, panel.y_growth, cfg.growth_params, min_rows=cfg.growth_min_rows)
    gr_version = registry.save(market, "growth", growth, gr_eval, meta | {"horizons": growth.horizons})
    ok, reason = growth_gate(gr_eval)
    if ok and promote:
        registry.promote(market, "growth", gr_version)
    report["growth"] = {"version": gr_version, "promoted": ok and promote, "gate": reason, "metrics": gr_eval}

    # Volatility outlook: P(next-21-session realized vol > today's 20-day vol)
    log.info("[%s] walk-forward: volatility outlook", market)
    vo_data = build_outlook_data(frames)
    vo_params = cfg.vol_outlook_params
    vo_eval = evaluate_vol_outlook(vo_data, cfg.n_splits, vo_params, min_train=cfg.min_train)
    report["vol_outlook"] = {"version": None, "promoted": False, "gate": "no data", "metrics": vo_eval}
    if vo_eval.get("n", 0):
        vo_model = fit_vol_outlook(vo_data.X, vo_data.y, vo_params)
        vo_model.reliability = vo_eval["reliability"]  # shipped confidence = out-of-sample accuracy
        vo_version = registry.save(market, "vol_outlook", vo_model, vo_eval, meta)
        ok, reason = vol_outlook_gate(vo_eval)
        if ok and promote:
            registry.promote(market, "vol_outlook", vo_version)
        report["vol_outlook"] = {
            "version": vo_version,
            "promoted": ok and promote,
            "gate": reason,
            "metrics": vo_eval,
        }

    # GARCH (fit on demand per ticker; evaluated here for the record)
    log.info("[%s] out-of-sample check: GARCH", market)
    garch = {t: evaluate_garch(frames[t]["close"]) for t in sorted(frames)[: cfg.garch_eval_tickers]}
    scored = [g for g in garch.values() if g.get("n", 0) > 0]
    report["garch"] = {
        "per_ticker": garch,
        "beats_naive_share": float(np.mean([g["qlike_garch"] < g["qlike_naive"] for g in scored]))
        if scored
        else None,
    }

    if registry.reports_dir is not None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        path = registry.reports_dir / f"{market.value}_training_{stamp}.json"
        path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


async def load_feature_frames(
    tickers: Sequence[str],
    market: MarketCode,
    period: Period,
    settings: Settings,
    columns: Sequence[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Feature frame per ticker. `columns` keeps only those, to save memory on large universes."""
    service = FeatureService(MarketDataService(settings))
    limit = asyncio.Semaphore(4)

    async def one(ticker: str) -> tuple[str, pd.DataFrame | None]:
        async with limit:
            try:
                result = await service.get_features(ticker, period, market)
            except Exception as exc:  # one bad ticker should not stop training
                log.warning("skipping %s: %s", ticker, exc)
                return ticker, None
            if result.ticker.market != market:
                log.warning("skipping %s: belongs to %s, not %s", ticker, result.ticker.market, market)
                return ticker, None
            frame = result.frame
            if columns is not None:
                frame = frame[[c for c in columns if c in frame.columns]].copy()
            return result.ticker.symbol, frame

    pairs = await asyncio.gather(*(one(t) for t in tickers))
    return {t: f for t, f in pairs if f is not None}


def _summary(report: dict[str, Any]) -> str:
    s, g = report["signal"], report["growth"]
    sm = s["metrics"]
    g1 = g["metrics"].get(str(GROWTH_HORIZONS[0]), {})
    lines = [
        f"Market {report['market']}: {len(report['tickers'])} tickers, {report['rows']} rows, "
        f"{report['start']} -> {report['end']}",
        f"  signal  v{s['version']}  promoted={s['promoted']}  ({s['gate']})",
        f"          Brier skill {sm.get('brier_skill', float('nan')):+.4f}  "
        f"balanced acc {sm.get('balanced_accuracy', float('nan')):.3f}  "
        f"buy edge {sm.get('buy_edge', float('nan')):+.4f}",
    ]
    if sm.get("folds"):
        lines.append(
            f"          positive walk-forward periods: {positive_folds(sm['folds'])} of {len(sm['folds'])}"
        )
    bt = sm.get("backtest") or {}
    if bt.get("tickers"):
        lines.append(
            f"          backtest ({bt['cost_bps']:g} bps): Sharpe {bt['ml_sharpe_mean']:.2f} vs "
            f"buy-and-hold {bt['bh_sharpe_mean']:.2f}; CAGR {bt['ml_cagr_mean']:+.1%} vs "
            f"{bt['bh_cagr_mean']:+.1%}; beats B&H on {bt['share_beating_bh']:.0%} of tickers"
        )
    lines += [
        f"  growth  v{g['version']}  promoted={g['promoted']}  ({g['gate']})",
        f"          1M pinball skill {g1.get('pinball_skill_mean', float('nan')):+.4f}  "
        f"coverage {g1.get('coverage_10_90', float('nan')):.2f}",
        f"  garch   beats naive on {report['garch']['beats_naive_share']} of tickers",
        *_vol_outlook_lines(report.get("vol_outlook")),
    ]
    return "\n".join(lines)


def _vol_outlook_lines(vo: dict[str, Any] | None) -> list[str]:
    if not vo or not vo["metrics"].get("n"):
        return ["  vol-outlook  no out-of-sample predictions"]
    m = vo["metrics"]
    folds = m["folds"]
    good = sum(1 for f in folds if f["accuracy"] > max(f["naive_accuracy"], f["majority_accuracy"]))
    return [
        f"  vol-outlook  v{vo['version']}  promoted={vo['promoted']}  ({vo['gate']})",
        f"          accuracy {m['accuracy']:.3f} vs naive {m['naive_accuracy']:.3f}; AUC {m['auc']:.3f}; "
        f"top-20% confidence accuracy {m['top20_accuracy']:.3f}; "
        f"beats baselines in {good}/{len(folds)} periods",
    ]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--market", choices=[m.value for m in MarketCode], required=True)
    parser.add_argument("--tickers", nargs="*", help="defaults to the market's training universe")
    parser.add_argument("--period", default=None, help="history to train on (default from settings)")
    parser.add_argument("--no-promote", action="store_true", help="evaluate and save, never promote")
    parser.add_argument("--default-params", action="store_true", help="ignore tuned hyperparameters")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    settings = get_settings()
    market = MarketCode(args.market)
    universe = settings.train_universe_us if market == MarketCode.US else settings.train_universe_in
    tickers = args.tickers or universe
    period = cast(Period, args.period or settings.train_period)

    frames = asyncio.run(load_feature_frames(tickers, market, period, settings))
    if len(frames) < 2:
        raise SystemExit(f"Need at least 2 tickers with data, got {len(frames)}")
    registry = ModelRegistry(settings.model_dir, settings.model_reports_dir)
    cfg = TrainingConfig.from_settings(settings)
    if not args.default_params:
        tuned = load_tuned_params(settings.tuning_dir, market.value)
        cfg.signal_params = tuned.get("signal", {})
        cfg.growth_params = tuned.get("growth", {})
        cfg.vol_outlook_params = tuned.get("vol_outlook", {})
        log.info("tuned hyperparameters used for: %s", ", ".join(tuned) or "none")
    report = train_market(market, frames, registry, cfg, not args.no_promote)
    print(_summary(report))


if __name__ == "__main__":
    main()
