"""Independently restore and validate fixed81 next-block XGBoost runs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import polars as pl
import xgboost as xgb
import yaml

from intraday_volatility.evaluation import add_losses
from intraday_volatility.fixed81_contract import validate_features
from intraday_volatility.fixed81_neural_data import split_for_neural
from intraday_volatility.io import atomic_json


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


parser = argparse.ArgumentParser()
parser.add_argument("run", type=Path)
parser.add_argument("--config", type=Path, default=Path("configs/author_v3.yaml"))
parser.add_argument("--allow-bounded", action="store_true")
args = parser.parse_args()

manifest = json.loads((args.run / "manifest.json").read_text())
if (
    manifest.get("model") != "xgboost"
    or manifest.get("target") != "next_intraday_block_log_rv"
    or manifest.get("model_provenance") != "paper_appendix_B_supplement_no_author_script"
):
    raise SystemExit("not a paper-supplement next-block XGBoost run")
if manifest.get("bounded") and not args.allow_bounded:
    raise SystemExit("bounded run requires --allow-bounded")
for raw_path, expected in manifest.get("inputs", {}).items():
    path = Path(raw_path)
    if not path.is_file() or digest(path) != expected:
        raise SystemExit(f"training input identity changed: {path}")

config = yaml.safe_load(args.config.read_text())
project = args.config.resolve().parent.parent
root = project / config["artifact_root"]
horizon = int(manifest["horizon"])
bins = 240 // horizon
observation_root = root / config["fixed_observation_directory"] / f"horizon={horizon}"
market_path = observation_root / "market_observations.parquet"
members = (
    pl.read_parquet(root / "reference/fixed_universe/members.parquet")
    .sort("ts_code")["ts_code"]
    .to_list()[: int(manifest["fixed_members"])]
)
calendar = (
    pl.read_parquet(root / "reference/trading_calendar.parquet")
    .filter(pl.col("is_observed_market_day"))
    .sort("trade_date")["trade_date"]
    .to_list()
)
windows = manifest["identity"]["windows"]
columns = manifest["identity"]["features"]
prediction = pl.read_parquet(args.run / "predictions.parquet")
keys = ["trade_date", "ts_code", "session", "time_block"]
if prediction.is_empty() or prediction.unique(keys).height != prediction.height:
    raise SystemExit("missing or duplicate next-block prediction keys")

binary = project / "rust/target/release/intraday-vol-features-v3-rust"
max_prediction_difference = 0.0
selected_trees = []
expected_rows = []
with tempfile.TemporaryDirectory(prefix="validate-fixed81-xgboost-") as temporary_name:
    temporary = Path(temporary_name)
    frames = {}
    feature_scheme = "augmented" if manifest["scheme"] == "augmented" else "universal"
    for code in members:
        output = temporary / f"{code}.parquet"
        subprocess.run(
            [
                str(binary),
                "--input",
                str(observation_root / f"stock={code}" / "observations.parquet"),
                "--market-input",
                str(market_path),
                "--output",
                str(output),
                "--horizon",
                str(horizon),
                "--model",
                "xgboost",
                "--scheme",
                feature_scheme,
                "--zero-policy",
                "origin-and-target",
            ],
            check=True,
            capture_output=True,
        )
        frame = pl.read_parquet(output)
        if sorted(name for name in frame.columns if name.startswith("f_")) != columns:
            raise SystemExit("independent feature order differs")
        validate_features(frame, code, calendar, bins, columns)
        frames[code] = frame

    for window_index, raw_window in enumerate(windows):
        start, end, finish = (int(value) for value in raw_window)
        parts_by_code = {}
        for code in members:
            parts, _ = split_for_neural(
                frames[code],
                calendar,
                start,
                end,
                finish,
                bins,
                int(config["validation_days"]),
            )
            parts_by_code[code] = parts
        model_entries = json.loads((args.run / f"window={window_index}" / "models.json").read_text())["models"]
        expected_model_count = len(members) if manifest["scheme"] == "single" else 1
        if len(model_entries) != expected_model_count:
            raise SystemExit("wrong stored next-block XGBoost model inventory")
        covered = []
        for entry in model_entries:
            group = entry["stocks"]
            covered.extend(group)
            if entry["features"] != columns:
                raise SystemExit("stored feature order differs")
            model_path = args.run / f"window={window_index}" / entry["model_path"]
            if digest(model_path) != entry["model_hash"]:
                raise SystemExit("stored model hash mismatch")
            audit = entry["training_audit"]
            history = np.asarray(audit["validation_rmse_by_round"], dtype=float)
            best_index = int(np.argmin(history))
            if (
                audit["best_iteration_zero_based"] != best_index
                or audit["selected_trees"] != best_index + 1
                or audit["selection_rounds_run"] != len(history)
                or len(history) > best_index + int(config["patience"]) + 1
            ):
                raise SystemExit("early-stopping audit is inconsistent")
            selected_trees.append(int(audit["selected_trees"]))
            train_rows = sum(parts_by_code[code]["train"].height for code in group)
            valid_rows = sum(parts_by_code[code]["validation"].height for code in group)
            if (
                entry["training_rows"] != train_rows
                or entry["validation_rows"] != valid_rows
                or audit["refit_rows"] != train_rows + valid_rows
            ):
                raise SystemExit("stored fitting sizes differ from independent splits")
            model = xgb.XGBRegressor()
            model.load_model(model_path)
            if model.get_booster().num_boosted_rounds() != audit["selected_trees"]:
                raise SystemExit("restored booster tree count differs")
            for code in group:
                test = parts_by_code[code]["test"]
                restored = model.predict(np.asarray(test.select(columns).to_numpy(), dtype=np.float32)).astype(np.float64)
                observed = prediction.filter(
                    (pl.col("window") == window_index) & (pl.col("ts_code") == code)
                ).sort(["trade_date", "session", "time_block"])
                difference = float(np.max(np.abs(restored - observed["prediction_log_rv"].to_numpy())))
                max_prediction_difference = max(max_prediction_difference, difference)
                np.testing.assert_allclose(restored, observed["prediction_log_rv"].to_numpy(), rtol=0.0, atol=0.0)
                expected_rows.append(
                    test.select("trade_date", "target_trade_date", "ts_code", "session", "time_block", "target_log_rv")
                    .with_columns(pl.lit(window_index).alias("window"))
                )
        if sorted(covered) != sorted(members):
            raise SystemExit("stored models do not cover the requested stock inventory exactly once")

expected = pl.concat(expected_rows).sort(keys)
actual = prediction.select(expected.columns).sort(keys)
if not actual.equals(expected):
    raise SystemExit("prediction keys, labels, zero mask, or rolling split differ")
losses = add_losses(prediction).group_by("ts_code").agg(pl.col("qlike", "log_mse").mean())
report = {
    "status": "passed",
    "model": "xgboost",
    "scheme": manifest["scheme"],
    "horizon": horizon,
    "rows": prediction.height,
    "stocks": len(members),
    "windows": len(windows),
    "bounded": bool(manifest["bounded"]),
    "stock_equal_qlike": float(losses["qlike"].mean()),
    "stock_equal_log_mse": float(losses["log_mse"].mean()),
    "selected_trees_min": min(selected_trees),
    "selected_trees_max": max(selected_trees),
    "max_prediction_difference": max_prediction_difference,
    "checks": [
        "input hashes",
        "independent Rust feature regeneration",
        "unique keys and canonical labels",
        "origin-and-target zero mask",
        "training and validation sizes",
        "early-stopping audit",
        "restored model predictions",
    ],
}
atomic_json(report, args.run / "validation.json")
print(json.dumps(report))
