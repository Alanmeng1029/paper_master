"""Run one author-parameterized LASSO for next-day daily RV."""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import sklearn
from sklearn.linear_model import Lasso
import yaml

from intraday_volatility.fixed81_nextday import nextday_lasso_windows, predictor_columns
from intraday_volatility.io import atomic_json, atomic_parquet


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split(frame: pl.DataFrame, calendar: list, left: int, right: int) -> pl.DataFrame:
    selected = frame.filter(
        (pl.col("trade_date") >= calendar[left]) & (pl.col("trade_date") < calendar[right])
    )
    if selected.height != right - left:
        raise RuntimeError("incomplete next-day origin grid")
    selected = selected.filter("sample_eligible")
    if selected.is_empty():
        raise RuntimeError("empty eligible next-day split")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/author_v3.yaml"))
    parser.add_argument("--task", choices=["daily2daily", "intraday10m2daily", "intraday30m2daily", "intraday60m2daily"], required=True)
    parser.add_argument("--scheme", choices=["single", "universal"], required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--max-windows", type=int)
    parser.add_argument("--max-stocks", type=int)
    parser.add_argument("--gram-precompute", action="store_true")
    args = parser.parse_args()
    if any(value is not None and value < 1 for value in (args.max_windows, args.max_stocks)):
        raise SystemExit("execution bounds must be positive")
    bounded = args.max_windows is not None or args.max_stocks is not None
    if bounded and args.output_root is None:
        raise SystemExit("bounded runs require --output-root")

    config = yaml.safe_load(args.config.read_text())
    project = args.config.resolve().parent.parent
    root = project / config["artifact_root"]
    input_root = root / "nextday_fixed81" / f"task={args.task}"
    manifest_path = input_root / "manifest.json"
    validation_path = input_root / "validation.json"
    if json.loads(validation_path.read_text()).get("status") != "passed":
        raise SystemExit("next-day inputs are not independently validated")
    if json.loads(manifest_path.read_text()).get("identity", {}).get("target") != "next_complete_daily_log_rv":
        raise SystemExit("wrong next-day label contract")
    members_path = root / "reference/fixed_universe/members.parquet"
    members = pl.read_parquet(members_path).sort("ts_code")["ts_code"].to_list()
    if len(members) != 81 or len(set(members)) != 81:
        raise SystemExit("wrong fixed81 inventory")
    if args.max_stocks is not None:
        members = members[:args.max_stocks]
    paths = [input_root / f"stock={code}" / "rows.parquet" for code in members]
    frames = {code: pl.read_parquet(path).sort("trade_date") for code, path in zip(members, paths, strict=True)}
    columns = predictor_columns(next(iter(frames.values())), args.scheme)
    if any(predictor_columns(frame, args.scheme) != columns for frame in frames.values()):
        raise RuntimeError("predictor schema differs across stocks")
    calendar_path = root / "reference/trading_calendar.parquet"
    calendar = pl.read_parquet(calendar_path).filter(pl.col("is_observed_market_day")).sort("trade_date")["trade_date"].to_list()
    windows = list(nextday_lasso_windows(
        len(calendar), initial=int(config["initial_train_days"]), step=int(config["lasso_update_days"]),
        warmup=20, train_days=int(config["lasso_train_days"]),
    ))
    if args.max_windows is not None:
        windows = windows[:args.max_windows]
    destination = args.output_root or root / "experiments_fixed81_nextday" / f"task={args.task}" / "model=lasso" / f"scheme={args.scheme}"
    if destination.exists():
        raise SystemExit(f"refusing to overwrite existing run: {destination}")

    source_paths = [args.config.resolve(), manifest_path, validation_path, members_path, calendar_path,
                    Path(__file__).resolve(), project / "src/intraday_volatility/fixed81_nextday.py", *paths]
    hashes = {str(path): digest(path) for path in source_paths}
    started = time.perf_counter()
    predictions = []
    models = []
    audits = []
    for window_index, window in enumerate(windows):
        groups = [[code] for code in members] if args.scheme == "single" else [members]
        for group in groups:
            train_parts = [split(frames[code], calendar, window["train_start"], window["train_end"]) for code in group]
            train = pl.concat(train_parts)
            estimator = Lasso(alpha=float(config["lasso_alpha"]), tol=float(config["lasso_tol"]),
                              max_iter=int(config["lasso_max_iter"]), copy_X=False,
                              precompute=args.gram_precompute)
            with warnings.catch_warnings(record=True) as notes:
                warnings.simplefilter("always")
                estimator.fit(train.select(columns).to_numpy(), train["target_daily_log_rv"].to_numpy())
            models.append({"window": window_index, "ts_code": group[0] if args.scheme == "single" else None,
                           "stocks": group, "features": columns, "coef": estimator.coef_.tolist(),
                           "intercept": float(estimator.intercept_), "n_iter": int(estimator.n_iter_),
                           "dual_gap": float(estimator.dual_gap_), "warnings": [str(note.message) for note in notes]})
            for code in group:
                test = split(frames[code], calendar, window["test_start"], window["test_end"])
                values = estimator.predict(test.select(columns).to_numpy())
                if not np.isfinite(values).all():
                    raise RuntimeError("nonfinite next-day LASSO prediction")
                predictions.append(test.select("trade_date", "target_trade_date", "ts_code", "target_daily_log_rv")
                                   .rename({"target_daily_log_rv": "target_log_rv"})
                                   .with_columns(pl.lit(window_index).alias("window"), pl.Series("prediction_log_rv", values)))
                audits.extend((
                    {"window": window_index, "split": "train", "ts_code": code, "eligible": train_parts[group.index(code)].height},
                    {"window": window_index, "split": "test", "ts_code": code, "eligible": test.height},
                ))
    result = pl.concat(predictions).sort(["trade_date", "ts_code"])
    if result.unique(["trade_date", "ts_code"]).height != result.height:
        raise RuntimeError("duplicate next-day LASSO prediction keys")
    for name, expected in hashes.items():
        if digest(Path(name)) != expected:
            raise RuntimeError(f"input changed during fitting: {name}")
    destination.mkdir(parents=True)
    atomic_parquet(result, destination / "predictions.parquet")
    atomic_json({"models": models}, destination / "models.json")
    atomic_json({"windows": windows, "splits": audits}, destination / "sample_audit.json")
    atomic_json({
        "model": "lasso", "scheme": args.scheme, "task": args.task, "target": "next_complete_daily_log_rv",
        "fixed_members": len(members), "rows": result.height, "windows": len(windows), "bounded": bounded,
        "features": len(columns), "seconds": time.perf_counter() - started,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "author_parameters": {"alpha": config["lasso_alpha"], "tol": config["lasso_tol"],
                              "max_iter": config["lasso_max_iter"], "rolling_days": config["lasso_train_days"],
                              "update_days": config["lasso_update_days"]},
        "feature_contract": "own daily/intraday RV only; no undefined Augmented LASSO",
        "nextday_embargo": "origin immediately before test start excluded from fitting",
        "sklearn": sklearn.__version__, "gram_precompute": args.gram_precompute, "inputs": hashes,
    }, destination / "manifest.json")
    print(json.dumps({"task": args.task, "scheme": args.scheme, "rows": result.height,
                      "windows": len(windows), "seconds": time.perf_counter() - started,
                      "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))


if __name__ == "__main__":
    main()
