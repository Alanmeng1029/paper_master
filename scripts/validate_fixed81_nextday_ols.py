"""Independent key, target, fitting, and prediction checks for next-day OLS/HAR."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from intraday_volatility.evaluation import add_losses
from intraday_volatility.fixed81_nextday import har_feature_frame, nextday_fitting_windows, predictor_columns
from intraday_volatility.io import atomic_json


parser = argparse.ArgumentParser()
parser.add_argument("run", type=Path)
parser.add_argument("--config", type=Path, default=Path("configs/author_v3.yaml"))
args = parser.parse_args()

manifest = json.loads((args.run / "manifest.json").read_text())
if manifest.get("model") not in ("ols", "har") or manifest.get("target") != "next_complete_daily_log_rv":
    raise SystemExit("not an OLS/HAR next-day run")
config = yaml.safe_load(args.config.read_text())
project = args.config.resolve().parent.parent
root = project / config["artifact_root"]
input_root = root / "nextday_fixed81" / f"task={manifest['task']}"
input_validation = json.loads((input_root / "validation.json").read_text())
if input_validation.get("status") != "passed":
    raise SystemExit("next-day inputs are not independently validated")
for path, expected_hash in manifest.get("inputs", {}).items():
    candidate = Path(path)
    if not candidate.is_file() or hashlib.sha256(candidate.read_bytes()).hexdigest() != expected_hash:
        raise SystemExit(f"training input identity changed: {path}")
prediction = pl.read_parquet(args.run / "predictions.parquet")
keys = ["trade_date", "ts_code"]
if prediction.is_empty() or prediction.unique(keys).height != prediction.height:
    raise SystemExit("missing or duplicate prediction keys")
if not prediction.select("target_log_rv", "prediction_log_rv").to_numpy().astype(float).shape[0] or not prediction["prediction_log_rv"].is_finite().all():
    raise SystemExit("nonfinite predictions")

calendar = pl.read_parquet(root / "reference/trading_calendar.parquet").filter(pl.col("is_observed_market_day")).sort("trade_date")["trade_date"].to_list()
windows = list(nextday_fitting_windows(
    len(calendar), initial=int(config["initial_train_days"]), step=int(config["update_days"]), warmup=20
))[: int(manifest["windows"])]
expected: list[pl.DataFrame] = []
members = pl.read_parquet(root / "reference/fixed_universe/members.parquet").sort("ts_code")["ts_code"].to_list()[:int(manifest["fixed_members"])]
frames = {}
for code in members:
    stock_path = input_root / f"stock={code}" / "rows.parquet"
    rows = pl.read_parquet(stock_path)
    frames[code] = rows
    for window_index, window in enumerate(windows):
        expected.append(
            rows.filter(
                (pl.col("trade_date") >= calendar[window["test_start"]])
                & (pl.col("trade_date") < calendar[window["test_end"]])
                & pl.col("sample_eligible")
            )
            .select("trade_date", "ts_code", "target_trade_date", "target_daily_log_rv")
            .rename({"target_daily_log_rv": "target_log_rv"})
            .with_columns(pl.lit(window_index).alias("window"))
        )
expected_frame = pl.concat(expected).sort(["trade_date", "ts_code"])
actual = prediction.select("trade_date", "ts_code", "target_trade_date", "target_log_rv", "window").sort(["trade_date", "ts_code"])
if not actual.equals(expected_frame):
    raise SystemExit("prediction keys, labels, zero mask, or next-day boundary differ from canonical input")

if manifest["model"] == "har":
    transformed = {}
    expected_columns = None
    for code, frame in frames.items():
        derived, columns = har_feature_frame(frame, manifest["scheme"])
        transformed[code] = derived
        if expected_columns is None:
            expected_columns = columns
        elif expected_columns != columns:
            raise SystemExit("independent HAR feature schemas differ across stocks")
    frames = transformed


def canonical_columns(frame: pl.DataFrame) -> list[str]:
    if manifest["model"] == "ols":
        return predictor_columns(frame, manifest["scheme"])
    _, columns = har_feature_frame(frame, manifest["scheme"])
    return columns


def split(frame: pl.DataFrame, left: int, right: int) -> pl.DataFrame:
    selected = frame.filter((pl.col("trade_date") >= calendar[left]) & (pl.col("trade_date") < calendar[right]))
    if selected.height != right - left:
        raise SystemExit("independent fitting split has an incomplete origin grid")
    return selected.filter("sample_eligible")


stored_models = json.loads((args.run / "models.json").read_text())["models"]
model_lookup = {(row["window"], row["ts_code"]): row for row in stored_models}
max_beta_difference = 0.0
max_prediction_difference = 0.0
for window_index, window in enumerate(windows):
    if manifest["scheme"] in ("universal", "augmented"):
        model = model_lookup[(window_index, None)]
        columns = model["features"]
        if columns != canonical_columns(next(iter(frames.values()))):
            raise SystemExit("stored pooled feature order differs from canonical schema")
        train = pl.concat([split(frame, window["train_start"], window["train_end"]) for frame in frames.values()])
        matrix = np.column_stack((np.ones(train.height), train.select(columns).to_numpy()))
        beta, *_ = np.linalg.lstsq(matrix, train["target_daily_log_rv"].to_numpy(), rcond=None)
        stored_beta = np.asarray(model["beta"])
        max_beta_difference = max(max_beta_difference, float(np.max(np.abs(beta - stored_beta))))
        np.testing.assert_allclose(stored_beta, beta, rtol=1e-11, atol=1e-11)
        for code, frame in frames.items():
            test = split(frame, window["test_start"], window["test_end"])
            restored = np.column_stack((np.ones(test.height), test.select(columns).to_numpy())) @ stored_beta
            observed = prediction.filter((pl.col("window") == window_index) & (pl.col("ts_code") == code)).sort("trade_date")
            difference = float(np.max(np.abs(restored - observed["prediction_log_rv"].to_numpy())))
            max_prediction_difference = max(max_prediction_difference, difference)
            np.testing.assert_allclose(observed["prediction_log_rv"], restored, rtol=1e-11, atol=1e-11)
    else:
        for code, frame in frames.items():
            model = model_lookup[(window_index, code)]
            columns = model["features"]
            if columns != canonical_columns(frame):
                raise SystemExit(f"stored feature order differs for {code}")
            train = split(frame, window["train_start"], window["train_end"])
            matrix = np.column_stack((np.ones(train.height), train.select(columns).to_numpy()))
            beta, *_ = np.linalg.lstsq(matrix, train["target_daily_log_rv"].to_numpy(), rcond=None)
            stored_beta = np.asarray(model["beta"])
            max_beta_difference = max(max_beta_difference, float(np.max(np.abs(beta - stored_beta))))
            np.testing.assert_allclose(stored_beta, beta, rtol=1e-11, atol=1e-11)
            test = split(frame, window["test_start"], window["test_end"])
            restored = np.column_stack((np.ones(test.height), test.select(columns).to_numpy())) @ stored_beta
            observed = prediction.filter((pl.col("window") == window_index) & (pl.col("ts_code") == code)).sort("trade_date")
            difference = float(np.max(np.abs(restored - observed["prediction_log_rv"].to_numpy())))
            max_prediction_difference = max(max_prediction_difference, difference)
            np.testing.assert_allclose(observed["prediction_log_rv"], restored, rtol=1e-11, atol=1e-11)

losses = add_losses(prediction).group_by("ts_code").agg(pl.col("qlike", "log_mse").mean())
result = {"status": "passed", "run": str(args.run), "rows": prediction.height,
          "stocks": len(members), "windows": len(windows), "bounded": bool(manifest.get("bounded")),
          "stock_equal_qlike": float(losses["qlike"].mean()),
          "stock_equal_log_mse": float(losses["log_mse"].mean()),
          "max_beta_difference": max_beta_difference,
          "max_prediction_difference": max_prediction_difference,
          "checks": ["unique keys", "finite predictions", "canonical labels", "daily zero mask",
                     "next-day embargo", "input hashes", f"independent {manifest['model'].upper()} refit", "restored predictions"]}
atomic_json(result, args.run / "validation.json")
print(json.dumps(result))
