"""Industry-pooled OLS extension on the fixed81 author-aligned feature grid."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import tempfile
import time

import numpy as np
import polars as pl
import yaml

from intraday_volatility.fixed81_contract import fitting_windows, validate_features
from intraday_volatility.io import atomic_json, atomic_parquet


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


p = argparse.ArgumentParser()
p.add_argument("--config", type=Path, default=Path("configs/author_v3.yaml"))
p.add_argument("--scheme", choices=["industry-universal", "industry-augmented"], required=True)
p.add_argument("--horizon", type=int, choices=[10, 30, 60], default=30)
p.add_argument("--max-windows", type=int)
p.add_argument("--output-root", type=Path)
args = p.parse_args()
if args.max_windows is not None and args.max_windows < 1:
    raise ValueError("positive max-windows required")
if args.max_windows is not None and args.output_root is None:
    raise ValueError("bounded validation requires explicit output-root")

started = time.perf_counter()
cfg = yaml.safe_load(args.config.read_text())
root = Path(cfg["artifact_root"])
obs = root / cfg["fixed_observation_directory"] / f"horizon={args.horizon}"
industry_root = root / "industry_inputs" / f"horizon={args.horizon}"
industry_manifest = json.loads((industry_root / "manifest.json").read_text())
if industry_manifest.get("asset") != "fixed81_static_industry_loo_inputs_v1":
    raise ValueError("wrong industry input identity")
mapping = pl.read_parquet(industry_root / "members.parquet").sort("ts_code")
if mapping.height != 69 or mapping["industry"].n_unique() != 15:
    raise ValueError("expected fixed 69-stock, 15-industry extension universe")
groups = {
    row["industry"]: row["ts_code"]
    for row in mapping.group_by("industry").agg(pl.col("ts_code").sort()).iter_rows(named=True)
}
if min(map(len, groups.values())) < 2:
    raise ValueError("industry pooling cannot include singleton groups")

binary = Path("rust/target/release/intraday-vol-features-v3-rust")
if not binary.is_file():
    raise ValueError("missing release feature binary")
calendar_file = root / "reference/trading_calendar.parquet"
calendar = (
    pl.read_parquet(calendar_file)
    .filter(pl.col("is_observed_market_day"))
    .sort("trade_date")["trade_date"]
    .to_list()
)
bins = 240 // args.horizon
policy = cfg["zero_rv_policy"]
if policy != "origin-and-target":
    raise ValueError("industry extension requires the frozen zero-RV policy")
destination = args.output_root or root / "experiments_fixed81_industry" / f"horizon={args.horizon}" / "model=ols" / f"scheme={args.scheme}"
if destination.exists():
    raise ValueError(f"refuse to overwrite run: {destination}")

input_paths = [
    args.config,
    Path(__file__),
    Path("src/intraday_volatility/fixed81_contract.py"),
    Path("src/intraday_volatility/fixed81_industry.py"),
    binary,
    calendar_file,
    industry_root / "manifest.json",
    industry_root / "members.parquet",
]
for code in mapping["ts_code"]:
    input_paths.append(obs / f"stock={code}" / "observations.parquet")
    if args.scheme == "industry-augmented":
        input_paths.append(industry_root / f"stock={code}" / "industry_loo_observations.parquet")
input_hashes = {str(path): digest(path) for path in input_paths}

with tempfile.TemporaryDirectory(prefix="fixed81-industry-linear-") as name:
    temporary = Path(name)
    feature_paths = {}
    feature_columns = None
    for code in mapping["ts_code"]:
        output = temporary / f"{code}.parquet"
        market = (
            industry_root / f"stock={code}" / "industry_loo_observations.parquet"
            if args.scheme == "industry-augmented"
            else obs / "market_observations.parquet"
        )
        command = [
            str(binary), "--input", str(obs / f"stock={code}" / "observations.parquet"),
            "--market-input", str(market), "--output", str(output), "--horizon", str(args.horizon),
            "--model", "ols", "--scheme", "augmented" if args.scheme == "industry-augmented" else "universal",
            "--zero-policy", policy,
        ]
        subprocess.run(command, check=True, capture_output=True)
        frame = pl.read_parquet(output)
        columns = sorted(column for column in frame.columns if column.startswith("f_"))
        expected = 20 * bins * (2 if args.scheme == "industry-augmented" else 1)
        if len(columns) != expected:
            raise ValueError("unexpected industry feature width")
        validate_features(frame, code, calendar, bins, columns)
        feature_columns = feature_columns or columns
        if columns != feature_columns:
            raise ValueError("feature order differs across stocks")
        feature_paths[code] = output

    predictions = []
    models = []
    audits = []
    windows = list(fitting_windows(len(calendar), int(cfg["initial_train_days"]), int(cfg["update_days"])))
    if args.max_windows:
        windows = windows[: args.max_windows]
    for window, (start, end, finish) in enumerate(windows):
        train_start, test_start = calendar[start], calendar[end]
        test_end = calendar[finish] if finish < len(calendar) else None
        expected_train = (end - start) * bins
        expected_test = (finish - end) * bins - int(finish == len(calendar))
        audits.append({
            "window": window, "train_start": str(train_start), "first_test_origin": str(test_start),
            "train_rows_per_stock": expected_train, "test_rows_per_stock": expected_test,
        })
        for industry, codes in sorted(groups.items()):
            xtx = np.zeros((len(feature_columns) + 1, len(feature_columns) + 1))
            xty = np.zeros(len(feature_columns) + 1)
            retained_train = 0
            for code in codes:
                train = pl.read_parquet(feature_paths[code]).filter(
                    (pl.col("trade_date") >= train_start) & (pl.col("trade_date") < test_start)
                )
                if train.height != expected_train:
                    raise ValueError("incomplete industry training grid")
                train = train.filter(pl.col("sample_eligible"))
                x = train.select(feature_columns).to_numpy()
                z = np.column_stack((np.ones(len(x)), x))
                y = train["target_log_rv"].to_numpy()
                xtx += z.T @ z
                xty += z.T @ y
                retained_train += len(y)
            beta = np.linalg.solve(xtx, xty)
            models.append({
                "window": window, "industry": industry, "stocks": codes, "features": feature_columns,
                "training_rows": retained_train, "beta": beta.tolist(),
            })
            for code in codes:
                frame = pl.read_parquet(feature_paths[code])
                test = frame.filter(pl.col("trade_date") >= test_start)
                if test_end is not None:
                    test = test.filter(pl.col("trade_date") < test_end)
                if test.height != expected_test:
                    raise ValueError("incomplete industry test grid")
                test = test.filter(pl.col("sample_eligible"))
                x = test.select(feature_columns).to_numpy()
                prediction = np.column_stack((np.ones(len(x)), x)) @ beta
                if not np.isfinite(prediction).all():
                    raise ValueError("nonfinite industry prediction")
                predictions.append(
                    test.select("trade_date", "target_trade_date", "ts_code", "session", "time_block", "target_log_rv")
                    .with_columns(pl.lit(window).alias("window"), pl.lit(industry).alias("industry"), pl.Series("prediction_log_rv", prediction))
                )

result = pl.concat(predictions).sort(["trade_date", "ts_code", "session", "time_block"])
keys = ["trade_date", "ts_code", "session", "time_block"]
if result.unique(keys).height != result.height or result["ts_code"].n_unique() != 69:
    raise ValueError("invalid industry prediction inventory")
for path, expected in input_hashes.items():
    if digest(Path(path)) != expected:
        raise ValueError(f"input changed during run: {path}")

destination.mkdir(parents=True)
atomic_parquet(result, destination / "predictions.parquet")
atomic_json(models, destination / "models.json")
atomic_json(audits, destination / "window_audit.json")
atomic_json(input_hashes, destination / "content_hashes.json")
delta = result["target_log_rv"].to_numpy() - result["prediction_log_rv"].to_numpy()
qlike = np.expm1(delta) - delta
stock = result.select("ts_code").with_columns(pl.Series("qlike", qlike), pl.Series("log_mse", delta ** 2)).group_by("ts_code").mean()
manifest = {
    "asset": "fixed81_static_industry_linear_extension_v1", "model": "ols", "scheme": args.scheme,
    "horizon": args.horizon, "stocks": 69, "industries": 15, "excluded_singleton_stocks": 12,
    "bounded": args.max_windows is not None, "windows": len(windows), "rows": result.height,
    "industry_feature": "leave-one-out peer mean log_rv" if args.scheme == "industry-augmented" else None,
    "comparison_universe": "industries with at least two fixed81 stocks",
    "zero_rv_policy": policy, "seconds": time.perf_counter() - started,
    "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    "stock_equal_qlike": float(stock["qlike"].mean()), "stock_equal_log_mse": float(stock["log_mse"].mean()),
}
atomic_json(manifest, destination / "manifest.json")
print(json.dumps(manifest, ensure_ascii=False))
