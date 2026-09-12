"""Disk-bounded OLS training with Rust-generated author-v3 features.

Rust materialises one stock into a temporary parquet. Python immediately adds
that batch to the normal equations, then removes it.  Features are never
persisted as a full wide matrix.
"""
from __future__ import annotations

import argparse
import json
import resource
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import polars as pl
import yaml


parser = argparse.ArgumentParser()
parser.add_argument("--config", type=Path, default=Path("configs/author_v3.yaml"))
parser.add_argument("--pool", required=True)
parser.add_argument("--horizon", type=int, choices=[10, 30, 60], required=True)
parser.add_argument("--scheme", choices=["single", "universal", "augmented"], required=True)
parser.add_argument("--binary", type=Path, default=Path("rust/target/release/intraday-vol-features-v3-rust"))
parser.add_argument("--temporary-root", type=Path, default=Path("/private/tmp/author-v3-ols-stream"))
parser.add_argument("--output-root", type=Path, help="Override the experiment root (required for a dry run).")
parser.add_argument("--max-stocks", type=int, help="Bounded preflight only: use the first N ever-member stocks.")
parser.add_argument("--max-windows", type=int, help="Bounded preflight only: run the first N OOS windows.")
args = parser.parse_args()
started = time.perf_counter()

config = yaml.safe_load(args.config.read_text())
root = Path(config["artifact_root"])
observations = sorted((root / "observations_rust").glob("stock=*/observations.parquet"))
if not observations:
    raise SystemExit("Rust observations are missing")
if not args.binary.is_file():
    raise SystemExit(f"Rust feature binary is missing: {args.binary}")
calendar = pl.read_parquet(root / "reference/trading_calendar.parquet").filter(pl.col("is_observed_market_day")).sort("trade_date")["trade_date"].to_list()
initial, step = int(config["initial_train_days"]), int(config["update_days"])
feature_scheme = "augmented" if args.scheme == "augmented" else "universal"
tmp = args.temporary_root / f"pool={args.pool}" / f"horizon={args.horizon}" / f"scheme={args.scheme}"
shutil.rmtree(tmp, ignore_errors=True)
tmp.mkdir(parents=True)


def feature(source: Path) -> pl.DataFrame:
    code = source.parent.name.removeprefix("stock=")
    dest = tmp / f"{code}.parquet"
    subprocess.run([str(args.binary), "--input", str(source), "--output", str(dest), "--horizon", str(args.horizon),
                    "--model", "ols", "--scheme", feature_scheme], check=True, capture_output=True, text=True)
    try:
        return pl.read_parquet(dest)
    finally:
        dest.unlink(missing_ok=True)


def select(frame: pl.DataFrame, start, end, *, target_before=None, member=False) -> pl.DataFrame:
    out = frame.filter((pl.col("trade_date") >= start) & (pl.col("trade_date") < end))
    if target_before is not None:
        out = out.filter(pl.col("target_trade_date") < target_before)
    if member:
        out = out.filter(pl.col("is_member"))
    return out


eligible_sources = []
for source in observations:
    # Membership is read from the formal Rust observation layer.  Do not filter
    # historical rows here: author training retains pre-entry history.
    membership = pl.scan_parquet(source).select(pl.col("is_member").any().alias("ever_member")).collect().item()
    if membership:
        eligible_sources.append(source)
if args.max_stocks is not None:
    if args.max_stocks < 1:
        raise SystemExit("--max-stocks must be positive")
    eligible_sources = eligible_sources[:args.max_stocks]
if not eligible_sources:
    raise SystemExit("no stocks are ever members of the requested pool")


out = []
for window, end_idx in enumerate(range(initial, len(calendar), step)):
    if args.max_windows is not None and window >= args.max_windows:
        break
    test_end_idx = min(len(calendar), end_idx + step)
    train_start, train_end = calendar[0], calendar[end_idx]
    test_start = calendar[end_idx]
    test_end = calendar[test_end_idx] if test_end_idx < len(calendar) else calendar[-1]
    if args.scheme in ("universal", "augmented"):
        xtx = xty = None
        feature_columns = None
        for source in eligible_sources:
            frame = feature(source)
            train = select(frame, train_start, train_end, target_before=test_start)
            if not train.height:
                continue
            feature_columns = feature_columns or sorted(c for c in train.columns if c.startswith("f_"))
            x = train.select(feature_columns).to_numpy()
            z = np.column_stack((np.ones(x.shape[0]), x))
            y = train["target_log_rv"].to_numpy()
            if xtx is None:
                xtx = z.T @ z; xty = z.T @ y
            else:
                xtx += z.T @ z; xty += z.T @ y
        if xtx is None or feature_columns is None:
            raise SystemExit(f"empty training window {window}")
        # Match hf_linear.py: beta = inv(X'X) X'y.  A singular matrix is an
        # audit failure, not a reason to silently change the estimator.
        beta = np.linalg.inv(xtx) @ xty
        for source in eligible_sources:
            frame = feature(source)
            test = select(frame, test_start, test_end, member=True)
            # Last partial OOS window includes the final observed date.
            if test_end_idx == len(calendar):
                test = frame.filter((pl.col("trade_date") >= test_start) & pl.col("is_member"))
            if not test.height:
                continue
            x = test.select(feature_columns).to_numpy()
            prediction = np.column_stack((np.ones(x.shape[0]), x)) @ beta
            out.append(test.select("trade_date", "target_trade_date", "ts_code", "session", "time_block", "target_log_rv").with_columns(
                pl.lit(args.pool).alias("pool"), pl.lit(args.horizon).alias("horizon_minutes"), pl.lit("ols").alias("model"),
                pl.lit(args.scheme).alias("scheme"), pl.lit(window).alias("window"), pl.Series("prediction_log_rv", prediction)))
    else:
        for source in eligible_sources:
            frame = feature(source)
            train = select(frame, train_start, train_end, target_before=test_start)
            test = select(frame, test_start, test_end, member=True)
            if test_end_idx == len(calendar): test = frame.filter((pl.col("trade_date") >= test_start) & pl.col("is_member"))
            features = sorted(c for c in frame.columns if c.startswith("f_"))
            if train.height < len(features) + 2 or not test.height:
                continue
            x = train.select(features).to_numpy(); z = np.column_stack((np.ones(x.shape[0]), x))
            beta = np.linalg.inv(z.T @ z) @ z.T @ train["target_log_rv"].to_numpy()
            tx = test.select(features).to_numpy(); prediction = np.column_stack((np.ones(tx.shape[0]), tx)) @ beta
            out.append(test.select("trade_date", "target_trade_date", "ts_code", "session", "time_block", "target_log_rv").with_columns(
                pl.lit(args.pool).alias("pool"), pl.lit(args.horizon).alias("horizon_minutes"), pl.lit("ols").alias("model"),
                pl.lit(args.scheme).alias("scheme"), pl.lit(window).alias("window"), pl.Series("prediction_log_rv", prediction)))

if not out: raise SystemExit("no predictions")
result = pl.concat(out).sort(["trade_date", "ts_code", "session", "time_block"])
experiment_root = args.output_root or (root / "experiments_rust")
dest = experiment_root / f"pool={args.pool}" / f"horizon={args.horizon}" / "model=ols" / f"scheme={args.scheme}"
dest.mkdir(parents=True, exist_ok=True)
result.write_parquet(dest / "predictions.parquet", compression="zstd")
(dest / "manifest.json").write_text(json.dumps({"implementation": "Rust streaming feature batches + Python author normal equations", "feature_source": str(args.binary), "feature_model": "ols", "feature_scheme": feature_scheme, "pool": args.pool, "horizon_minutes": args.horizon, "rows": result.height, "symbols": result["ts_code"].n_unique(), "windows": result["window"].n_unique(), "eligible_stocks": len(eligible_sources), "temporary_features_retained": False, "bounded_preflight": bool(args.max_stocks or args.max_windows), "elapsed_seconds": time.perf_counter() - started, "python_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}, indent=2) + "\n")
shutil.rmtree(tmp, ignore_errors=True)
print({"rows": result.height, "symbols": result["ts_code"].n_unique(), "windows": result["window"].n_unique(), "elapsed_seconds": round(time.perf_counter() - started, 3), "python_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
