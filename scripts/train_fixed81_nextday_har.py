"""Run one fixed81 HAR next-day daily-RV experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from intraday_volatility.fixed81_nextday import har_feature_frame, nextday_fitting_windows
from intraday_volatility.io import atomic_json, atomic_parquet


parser = argparse.ArgumentParser()
parser.add_argument("--config", type=Path, default=Path("configs/author_v3.yaml"))
parser.add_argument("--task", choices=["daily2daily", "intraday10m2daily", "intraday30m2daily", "intraday60m2daily"], required=True)
parser.add_argument("--scheme", choices=["single", "universal", "augmented"], required=True)
parser.add_argument("--output-root", type=Path)
parser.add_argument("--max-windows", type=int)
parser.add_argument("--max-stocks", type=int)
args = parser.parse_args()
started = time.perf_counter()

config = yaml.safe_load(args.config.read_text())
project = args.config.resolve().parent.parent
root = project / config["artifact_root"]
input_root = root / "nextday_fixed81" / f"task={args.task}"
input_manifest_path = input_root / "manifest.json"
input_validation_path = input_root / "validation.json"
if not input_manifest_path.is_file() or not input_validation_path.is_file():
    raise SystemExit(f"validated next-day inputs are unavailable for {args.task}")
input_manifest = json.loads(input_manifest_path.read_text())
input_validation = json.loads(input_validation_path.read_text())
if input_manifest.get("identity", {}).get("target") != "next_complete_daily_log_rv" or input_validation.get("status") != "passed":
    raise SystemExit("wrong or unvalidated next-day target contract")
members = pl.read_parquet(root / "reference/fixed_universe/members.parquet").sort("ts_code")["ts_code"].to_list()
if args.max_stocks is not None:
    if args.max_stocks < 1:
        raise SystemExit("--max-stocks must be positive")
    members = members[:args.max_stocks]
if args.max_windows is not None and args.max_windows < 1:
    raise SystemExit("--max-windows must be positive")
if (args.max_stocks is not None or args.max_windows is not None) and args.output_root is None:
    raise SystemExit("bounded runs require --output-root")
destination = args.output_root or root / "experiments_fixed81_nextday" / f"task={args.task}" / "model=har" / f"scheme={args.scheme}"
if destination.exists():
    raise SystemExit(f"refusing to overwrite existing run: {destination}")

paths = [input_root / f"stock={code}" / "rows.parquet" for code in members]
if any(not path.is_file() for path in paths):
    raise SystemExit("next-day stock inventory is incomplete")
frames = {}
columns = None
for code, path in zip(members, paths, strict=True):
    frame, local_columns = har_feature_frame(pl.read_parquet(path).sort("trade_date"), args.scheme)
    if columns is None:
        columns = local_columns
    elif columns != local_columns:
        raise RuntimeError(f"HAR predictor schema mismatch for {code}")
    frames[code] = frame
assert columns is not None

calendar = pl.read_parquet(root / "reference/trading_calendar.parquet").filter(pl.col("is_observed_market_day")).sort("trade_date")["trade_date"].to_list()
windows = list(nextday_fitting_windows(len(calendar), initial=int(config["initial_train_days"]),
                                       step=int(config["update_days"]), warmup=20))
if args.max_windows is not None:
    windows = windows[:args.max_windows]


def split(frame: pl.DataFrame, left: int, right: int) -> pl.DataFrame:
    out = frame.filter((pl.col("trade_date") >= calendar[left]) & (pl.col("trade_date") < calendar[right]))
    if out.height != right - left:
        raise RuntimeError("incomplete next-day origin grid")
    out = out.filter("sample_eligible")
    if out.is_empty():
        raise RuntimeError("zero daily-RV filter removed an entire split")
    return out


predictions = []
models = []
audit = []
for window_index, window in enumerate(windows):
    if args.scheme in ("universal", "augmented"):
        train = pl.concat([split(frame, window["train_start"], window["train_end"]) for frame in frames.values()])
        matrix = np.column_stack((np.ones(train.height), train.select(columns).to_numpy()))
        beta, *_ = np.linalg.lstsq(matrix, train["target_daily_log_rv"].to_numpy(), rcond=None)
        models.append({"window": window_index, "ts_code": None, "features": columns, "beta": beta.tolist()})
        audit.append({"window": window_index, "split": "train", "ts_code": "__pooled__", "eligible": train.height})
        for code, frame in frames.items():
            test = split(frame, window["test_start"], window["test_end"])
            prediction = np.column_stack((np.ones(test.height), test.select(columns).to_numpy())) @ beta
            predictions.append(test.select("trade_date", "target_trade_date", "ts_code", "target_daily_log_rv").rename(
                {"target_daily_log_rv": "target_log_rv"}).with_columns(
                    pl.lit(window_index).alias("window"), pl.Series("prediction_log_rv", prediction)))
            audit.append({"window": window_index, "split": "test", "ts_code": code, "eligible": test.height})
    else:
        for code, frame in frames.items():
            train = split(frame, window["train_start"], window["train_end"])
            test = split(frame, window["test_start"], window["test_end"])
            matrix = np.column_stack((np.ones(train.height), train.select(columns).to_numpy()))
            beta, *_ = np.linalg.lstsq(matrix, train["target_daily_log_rv"].to_numpy(), rcond=None)
            models.append({"window": window_index, "ts_code": code, "features": columns, "beta": beta.tolist()})
            prediction = np.column_stack((np.ones(test.height), test.select(columns).to_numpy())) @ beta
            predictions.append(test.select("trade_date", "target_trade_date", "ts_code", "target_daily_log_rv").rename(
                {"target_daily_log_rv": "target_log_rv"}).with_columns(
                    pl.lit(window_index).alias("window"), pl.Series("prediction_log_rv", prediction)))
            audit.extend(({"window": window_index, "split": "train", "ts_code": code, "eligible": train.height},
                          {"window": window_index, "split": "test", "ts_code": code, "eligible": test.height}))

result = pl.concat(predictions).sort(["trade_date", "ts_code"])
if result.is_empty() or not result["prediction_log_rv"].is_finite().all() or result.unique(["trade_date", "ts_code"]).height != result.height:
    raise RuntimeError("invalid HAR next-day predictions")
destination.mkdir(parents=True, exist_ok=False)
atomic_parquet(result, destination / "predictions.parquet")
atomic_json({"model": "har", "scheme": args.scheme, "task": args.task, "target": "next_complete_daily_log_rv",
             "fixed_members": len(members), "rows": result.height, "windows": len(windows),
             "bounded": args.max_stocks is not None or args.max_windows is not None,
             "feature_contract": "author hf_hard daily 2/5/10/20; Intraday2Daily replaces current daily term and uses prior 2/5/10/19 summaries",
             "nextday_embargo": "origin immediately before test start excluded from fitting",
             "seconds": time.perf_counter() - started,
             "inputs": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in [args.config, input_manifest_path, input_validation_path, Path(__file__), *paths]}},
            destination / "manifest.json")
atomic_json({"windows": windows, "splits": audit}, destination / "sample_audit.json")
atomic_json({"models": models}, destination / "models.json")
print(json.dumps({"task": args.task, "model": "har", "scheme": args.scheme,
                  "features": len(columns), "rows": result.height, "windows": len(windows)}))
