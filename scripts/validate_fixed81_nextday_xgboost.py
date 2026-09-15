"""Independently restore and validate a fixed81 next-day XGBoost run."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb
import yaml

from intraday_volatility.evaluation import add_losses
from intraday_volatility.fixed81_nextday import nextday_fitting_windows, predictor_columns
from intraday_volatility.io import atomic_json


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split(frame: pl.DataFrame, calendar: list, left: int, right: int) -> pl.DataFrame:
    selected = frame.filter(
        (pl.col("trade_date") >= calendar[left]) & (pl.col("trade_date") < calendar[right])
    )
    if selected.height != right - left:
        raise SystemExit("independent split has an incomplete origin grid")
    selected = selected.filter("sample_eligible")
    if selected.is_empty():
        raise SystemExit("zero daily-RV filter removed an entire split")
    return selected


parser = argparse.ArgumentParser()
parser.add_argument("run", type=Path)
parser.add_argument("--config", type=Path, default=Path("configs/author_v3.yaml"))
args = parser.parse_args()
manifest = json.loads((args.run / "manifest.json").read_text())
if (manifest.get("model") != "xgboost" or manifest.get("target") != "next_complete_daily_log_rv"
        or manifest.get("model_provenance") != "paper_appendix_B_supplement"):
    raise SystemExit("not a paper-supplement next-day XGBoost run")
for name, expected in manifest.get("inputs", {}).items():
    path = Path(name)
    if not path.is_file() or digest(path) != expected:
        raise SystemExit(f"training input identity changed: {name}")

config = yaml.safe_load(args.config.read_text())
project = args.config.resolve().parent.parent
root = project / config["artifact_root"]
input_root = root / "nextday_fixed81" / f"task={manifest['task']}"
if json.loads((input_root / "validation.json").read_text()).get("status") != "passed":
    raise SystemExit("canonical next-day inputs are no longer validated")
members = (pl.read_parquet(root / "reference/fixed_universe/members.parquet")
           .sort("ts_code")["ts_code"].to_list()[:int(manifest["fixed_members"])])
frames = {code: pl.read_parquet(input_root / f"stock={code}" / "rows.parquet").sort("trade_date")
          for code in members}
columns = predictor_columns(next(iter(frames.values())), manifest["scheme"])
calendar = (pl.read_parquet(root / "reference/trading_calendar.parquet")
            .filter(pl.col("is_observed_market_day")).sort("trade_date")["trade_date"].to_list())
windows = list(nextday_fitting_windows(
    len(calendar), initial=int(config["initial_train_days"]), step=int(config["update_days"]),
    warmup=20, validation_days=int(config["validation_days"])))[:int(manifest["windows"])]
prediction = pl.read_parquet(args.run / "predictions.parquet")
if prediction.is_empty() or prediction.unique(["trade_date", "ts_code"]).height != prediction.height:
    raise SystemExit("missing or duplicate prediction keys")

expected_rows = []
max_prediction_difference = 0.0
selected_trees = []
for window_index, window in enumerate(windows):
    window_root = args.run / f"window={window_index}"
    model_entries = json.loads((window_root / "models.json").read_text())["models"]
    expected_models = 1 if manifest["scheme"] in ("universal", "augmented") else len(members)
    if len(model_entries) != expected_models:
        raise SystemExit("wrong model inventory")
    for entry in model_entries:
        if entry["features"] != columns:
            raise SystemExit("stored feature order differs from canonical input")
        model_path = window_root / entry["model_path"]
        if digest(model_path) != entry["model_hash"]:
            raise SystemExit("stored XGBoost model hash mismatch")
        audit = entry["training_audit"]
        history = audit["validation_rmse_by_round"]
        best_index = int(np.argmin(np.asarray(history)))
        if (audit["selected_trees"] != best_index + 1
                or audit["best_iteration_zero_based"] != best_index
                or audit["selection_rounds_run"] != len(history)):
            raise SystemExit("tree selection audit is internally inconsistent")
        if len(history) > best_index + int(config["patience"]) + 1:
            raise SystemExit("early stopping did not stop at the configured patience")
        selected_trees.append(int(audit["selected_trees"]))
        model = xgb.XGBRegressor()
        model.load_model(model_path)
        # XGBoost 3.2 restores the fitted trees exactly but does not repopulate the
        # sklearn constructor kwargs on a fresh wrapper.  The immutable input hashes
        # cover the config and trainer source; the fitted booster independently proves
        # the selected number of trees.
        if model.get_booster().num_boosted_rounds() != audit["selected_trees"]:
            raise SystemExit("restored booster tree count differs from selection audit")
        target_members = members if entry["ts_code"] is None else [entry["ts_code"]]
        train = pl.concat([split(frames[code], calendar, window["train_start"], window["train_end"])
                           for code in target_members])
        valid = pl.concat([split(frames[code], calendar, window["validation_start"], window["validation_end"])
                           for code in target_members])
        if (entry["training_rows"] != train.height or entry["validation_rows"] != valid.height
                or audit["refit_rows"] != train.height + valid.height):
            raise SystemExit("stored split sizes differ from canonical inputs")
        for code in target_members:
            test = split(frames[code], calendar, window["test_start"], window["test_end"])
            restored = model.predict(np.asarray(test.select(columns).to_numpy(), dtype=np.float32)).astype(np.float64)
            observed = prediction.filter((pl.col("window") == window_index) & (pl.col("ts_code") == code)).sort("trade_date")
            difference = float(np.max(np.abs(restored - observed["prediction_log_rv"].to_numpy())))
            max_prediction_difference = max(max_prediction_difference, difference)
            np.testing.assert_allclose(restored, observed["prediction_log_rv"].to_numpy(), rtol=0, atol=0)
            expected_rows.append(test.select("trade_date", "target_trade_date", "ts_code", "target_daily_log_rv")
                                 .rename({"target_daily_log_rv": "target_log_rv"})
                                 .with_columns(pl.lit(window_index).alias("window")))

expected = pl.concat(expected_rows).sort(["trade_date", "ts_code"])
actual = prediction.select(expected.columns).sort(["trade_date", "ts_code"])
if not actual.equals(expected):
    raise SystemExit("prediction keys, labels, daily zero mask, or next-day boundary differ")
losses = add_losses(prediction).group_by("ts_code").agg(pl.col("qlike", "log_mse").mean())
report = {"status": "passed", "model": "xgboost", "task": manifest["task"],
          "scheme": manifest["scheme"], "rows": prediction.height, "stocks": len(members),
          "windows": len(windows), "bounded": bool(manifest.get("bounded")),
          "stock_equal_qlike": float(losses["qlike"].mean()),
          "stock_equal_log_mse": float(losses["log_mse"].mean()),
          "selected_trees_min": min(selected_trees), "selected_trees_max": max(selected_trees),
          "max_prediction_difference": max_prediction_difference,
          "checks": ["input hashes", "unique keys", "canonical labels", "daily zero mask",
                     "next-day embargo", "training and validation sizes", "early stopping audit",
                     "frozen hyperparameters", "restored model predictions"]}
atomic_json(report, args.run / "validation.json")
print(json.dumps(report))
