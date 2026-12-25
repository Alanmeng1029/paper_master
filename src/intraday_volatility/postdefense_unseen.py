"""P6: frozen 30m models on the existing 16-stock list, causal own clipping."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import polars as pl
import torch

from .author_protocol import author_transform
from .fixed81_estimators import author_mlp, paper_lstm
from .postdefense import BASE, KEYS, read_freeze, digest, verify_hashes
from .postdefense_cluster import lag_matrix
from .postdefense_train import predict, checked_predictions
from .io import atomic_json, atomic_parquet, peak_rss_bytes, rss_limit_bytes


def frozen_model(kind, scheme, window):
    width = 160 * (2 if scheme == "augmented" else 1)
    if kind == "ols":
        path = BASE / f"experiments_fixed81_zero_filtered/horizon=30/model=ols/scheme={scheme}/models.json"
        entries = json.loads(path.read_text())
        entry = next(e for e in entries if e["window"] == window)
        if entry["features"] != [f"f_{i:04}" for i in range(width)]:
            raise ValueError("unseen OLS feature order mismatch")
        return np.array(entry["beta"]), None, {str(path): digest(path)}
    if kind == "mlp":
        run = BASE / f"experiments_fixed81_zero_filtered_mps/horizon=30/model=mlp/scheme={scheme}"
    else:
        run = BASE / f"experiments_fixed81/model=lstm/scheme={scheme}/horizon=30/layout=day"
    directory = run / f"window={window}"
    entry_path = directory / "models.json"
    entry = json.loads(entry_path.read_text())["models"][0]
    if entry["feature_columns"] != [f"f_{i:04}" for i in range(width)]:
        raise ValueError("unseen neural feature order mismatch")
    if len(entry["stocks"]) != 81 or entry["seed"] != 42:
        raise ValueError("unseen checkpoint membership/seed mismatch")
    hashes = {str(directory / p): h for p, h in entry["checkpoint_hashes"].items()}
    hashes[str(entry_path)] = digest(entry_path)
    verify_hashes(hashes)
    weights = next(Path(p) for p in hashes if p.endswith("weights.pt"))
    stats_path = next(Path(p) for p in hashes if p.endswith("normalization.npz"))
    model = author_mlp(width) if kind == "mlp" else paper_lstm(20, width // 20)
    if kind == "lstm" and entry.get("sequence_length", entry["training_audit"].get("architecture", {}).get("sequence_length")) != 20:
        raise ValueError("unseen LSTM must use the historical 30m day layout")
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    return model, dict(np.load(stats_path)), hashes


def own_observation(code, dates, cutoff):
    n = len(dates) * 8
    indices = np.arange(n)
    grid = pl.DataFrame(dict(trade_date=np.repeat(dates, 8), slot=indices % 8,
                             session=np.where(indices % 8 < 4, "AM", "PM"),
                             time_block=(indices % 4).astype(np.int16))).with_columns(pl.col("trade_date").cast(pl.Date))
    paths = sorted((BASE / f"intervals_by_stock/ts_code={code}").glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no interval shards for {code}")
    raw = pl.scan_parquet(paths).filter(pl.col("horizon_minutes") == 30).select("trade_date", "session", "time_block", "rv_1m", "structural_complete").collect()
    if raw.unique(["trade_date", "session", "time_block"]).height != raw.height:
        raise ValueError("duplicate raw unseen intervals")
    joined = grid.join(raw, on=["trade_date", "session", "time_block"], how="left").sort("trade_date", "slot")
    observed = joined["structural_complete"].fill_null(False).to_numpy()
    rv = joined["rv_1m"].to_numpy().astype(float)
    rv[~observed] = np.nan
    fit = joined["trade_date"].to_numpy() < np.datetime64(cutoff)
    filled, _ = author_transform(rv, clip=False, fit_mask=fit)
    clipped, bounds = author_transform(rv, clip=True, fit_mask=fit)
    if bounds is None:
        raise ValueError("no pre-window history for unseen stock")
    return joined.select("trade_date", "slot", "session", "time_block"), np.log(clipped + 1e-16), filled == 0, bounds, paths


def run(root, full=False, resume=False):
    frozen = read_freeze(root)
    # Matches the historical isolated Table 4 inference worker on this Mac.
    torch.set_num_threads(1)
    codes = sorted(pl.read_parquet(BASE / "table4_unseen_2021_expanded_60m/members.parquet")["ts_code"].to_list())
    if len(codes) != 16 or set(codes) & set(frozen["members"]["81"]):
        raise ValueError("unseen membership mismatch")
    dates = np.array(frozen["calendar"], dtype="datetime64[D]")
    market_path = BASE / "observations_fixed81_zero_flags/horizon=30/market_observations.parquet"
    market = pl.read_parquet(market_path).sort("trade_date", "slot")["market_log_rv"].to_numpy()
    windows = frozen["config"]["unseen_windows"] if full else [2]
    for w in windows:
        started = time.perf_counter()
        destination = root / f"unseen/window={w}"
        marker = destination / "complete.json"
        if marker.exists():
            prior = json.loads(marker.read_text())
            if not resume or prior["freeze_hash"] != digest(root / "freeze.json"):
                raise ValueError("unseen resume identity mismatch")
            verify_hashes(prior["source_hashes"])
            verify_hashes({str(destination / p): h for p, h in prior["hashes"].items()})
            continue
        destination.mkdir(parents=True, exist_ok=True)
        start, end, finish = frozen["windows"][w]
        cutoff = dates[end]
        models, source_hashes = {}, {str(market_path): digest(market_path)}
        for kind in ("ols", "mlp", "lstm"):
            for scheme in ("universal", "augmented"):
                model, stats, hashes = frozen_model(kind, scheme, w)
                models[(kind, scheme)] = model, stats
                source_hashes.update(hashes)
        predictions, audits = {}, []
        for code in codes:
            grid, own, zero, bounds, paths = own_observation(code, dates, cutoff)
            source_hashes.update({str(p): digest(p) for p in paths})
            origins = np.arange(159, len(own) - 1)
            base = grid[origins.tolist()].select("trade_date", "session", "time_block").with_columns(
                pl.lit(code).alias("ts_code"), pl.Series("target_trade_date", grid["trade_date"][origins + 1]),
                pl.Series("target_log_rv", own[origins + 1]), pl.lit(w).alias("window"))
            eligible = ~(zero[origins] | zero[origins + 1])
            x_own = lag_matrix(own[:, None], 30)
            valid = np.isfinite(x_own).all(axis=1) & np.isfinite(own[origins + 1]) & eligible
            test = valid & (origins >= end * 8) & (origins < finish * 8)
            train = valid & (origins < end * 8) & (origins + 1 <= end * 8)
            if not test.any() or train.sum() < 161:
                raise ValueError("insufficient unseen training/test coverage")
            design = np.column_stack((np.ones(train.sum()), x_own[train]))
            beta, _, rank, singular = np.linalg.lstsq(design, own[origins + 1][train], rcond=None)
            if rank != 161:
                raise ValueError(f"rank-deficient unseen OLS {code}: {rank}")
            np.save(destination / f"ols_{code}.npy", beta)
            unseen = np.column_stack((np.ones(test.sum()), x_own[test])) @ beta
            part = base.filter(pl.Series(test)).with_columns(pl.Series("prediction_log_rv", unseen))
            predictions.setdefault("ols_unseen", []).append(part)
            for (kind, scheme), (model, stats) in models.items():
                x = x_own if scheme == "universal" else lag_matrix(np.column_stack((own, market)), 30)
                pred = predict(model, stats, x[test], kind)
                restored, restored_stats, _ = frozen_model(kind, scheme, w)
                np.testing.assert_allclose(pred, predict(restored, restored_stats, x[test], kind), rtol=1e-6, atol=1e-6)
                predictions.setdefault(f"{kind}_{scheme}", []).append(base.filter(pl.Series(test)).with_columns(pl.Series("prediction_log_rv", pred)))
            audits.append(dict(ts_code=code, training_rows=int(train.sum()), test_rows=int(test.sum()), rank=int(rank),
                               clipping_bounds=bounds, fit_end_exclusive=str(cutoff), first_test_date=str(base.filter(pl.Series(test))["trade_date"].min())))
            print(json.dumps(dict(stage="P6", window=w, stock=code, completed=len(audits), total=16)), flush=True)
        reference = None
        summary = []
        for name, parts in predictions.items():
            frame = checked_predictions(pl.concat(parts), reference)
            reference = frame
            if sorted(frame["ts_code"].unique().to_list()) != codes:
                raise ValueError("missing unseen stock")
            atomic_parquet(frame, destination / f"{name}.parquet")
            means = frame.group_by("ts_code").agg(pl.col("qlike", "log_mse").mean())
            summary.append(dict(model=name, qlike=means["qlike"].mean(), log_mse=means["log_mse"].mean(), rows=frame.height, stocks=16))
            means.with_columns(pl.lit(name).alias("model")).write_csv(destination / f"{name}_per_stock.csv")
        pl.DataFrame(summary).write_csv(destination / "summary.csv")
        atomic_json(dict(stocks=audits, preprocessing="causal_heldout", shared_weights_updated=False, market_members=81), destination / "audit.json")
        verify_hashes(source_hashes)
        rss = peak_rss_bytes()
        if rss > rss_limit_bytes():
            raise ValueError("P6 RSS gate exceeded")
        atomic_json(dict(status="passed", freeze_hash=digest(root / "freeze.json"), seconds=time.perf_counter() - started,
                         peak_rss_bytes=rss, source_hashes=source_hashes, independent_ols_fits=16, frozen_inference_models=6,
                         hashes={str(p.relative_to(destination)): digest(p) for p in destination.iterdir() if p.is_file() and p != marker}), marker)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.root, args.full, args.resume)
