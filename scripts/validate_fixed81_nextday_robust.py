"""Independently refit and restore a fixed81 SHAR/HARQ next-day run."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from intraday_volatility.evaluation import add_losses
from intraday_volatility.io import atomic_json


parser = argparse.ArgumentParser()
parser.add_argument("run", type=Path)
parser.add_argument("--config", type=Path, default=Path("configs/author_v3.yaml"))
parser.add_argument("--allow-bounded", action="store_true")
args = parser.parse_args()
manifest = json.loads((args.run / "manifest.json").read_text())
if manifest.get("model") not in ("shar", "harq"):
    raise SystemExit("run is not SHAR/HARQ")
if manifest.get("bounded") and not args.allow_bounded:
    raise SystemExit("bounded trial requires --allow-bounded")
config = yaml.safe_load(args.config.read_text())
root = args.config.resolve().parent.parent / config["artifact_root"]
input_root = root / "nextday_robust_fixed81" / f"task={manifest['task']}"
input_validation = json.loads((input_root / "validation.json").read_text())
if input_validation.get("status") != "passed":
    raise SystemExit("robust input layer is not independently validated")
members = pl.read_parquet(root / "reference/fixed_universe/members.parquet").sort("ts_code")["ts_code"].to_list()[:manifest["fixed_members"]]
frames = {code: pl.read_parquet(input_root / f"stock={code}" / "rows.parquet").sort("trade_date") for code in members}
prediction = pl.read_parquet(args.run / "predictions.parquet").sort(["window", "ts_code", "trade_date"])
models = json.loads((args.run / "models.json").read_text())["models"]
audit = json.loads((args.run / "sample_audit.json").read_text())
windows = audit["windows"]
calendar = pl.read_parquet(root / "reference/trading_calendar.parquet").filter(pl.col("is_observed_market_day")).sort("trade_date")["trade_date"].to_list()
if prediction.unique(["trade_date", "ts_code"]).height != prediction.height or not prediction["prediction_log_rv"].is_finite().all():
    raise SystemExit("prediction keys are duplicate or nonfinite")
for path, expected in manifest["inputs"].items():
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
        raise SystemExit(f"input hash changed: {path}")


def split(frame: pl.DataFrame, left: int, right: int) -> pl.DataFrame:
    return frame.filter((pl.col("trade_date") >= calendar[left]) & (pl.col("trade_date") < calendar[right]) & pl.col("sample_eligible"))


lookup = {(entry["window"], entry["ts_code"]): entry for entry in models}
max_beta_difference = 0.0
max_prediction_difference = 0.0
for window_index, window in enumerate(windows):
    if manifest["scheme"] in ("universal", "augmented"):
        stored = lookup[(window_index, None)]
        columns = stored["features"]
        train = pl.concat([split(frame, window["train_start"], window["train_end"]) for frame in frames.values()])
        beta, *_ = np.linalg.lstsq(np.column_stack((np.ones(train.height), train.select(columns).to_numpy())),
                                   train["target_daily_log_rv"].to_numpy(), rcond=None)
        entries = [(code, frame, beta, stored) for code, frame in frames.items()]
    else:
        entries = []
        for code, frame in frames.items():
            stored = lookup[(window_index, code)]
            columns = stored["features"]
            train = split(frame, window["train_start"], window["train_end"])
            beta, *_ = np.linalg.lstsq(np.column_stack((np.ones(train.height), train.select(columns).to_numpy())),
                                       train["target_daily_log_rv"].to_numpy(), rcond=None)
            entries.append((code, frame, beta, stored))
    for code, frame, beta, stored in entries:
        stored_beta = np.asarray(stored["beta"])
        difference = float(np.max(np.abs(beta - stored_beta)))
        max_beta_difference = max(max_beta_difference, difference)
        np.testing.assert_allclose(beta, stored_beta, rtol=1e-11, atol=1e-11)
        test = split(frame, window["test_start"], window["test_end"])
        restored = np.column_stack((np.ones(test.height), test.select(stored["features"]).to_numpy())) @ stored_beta
        observed = prediction.filter((pl.col("window") == window_index) & (pl.col("ts_code") == code)).sort("trade_date")
        np.testing.assert_array_equal(observed["target_log_rv"], test["target_daily_log_rv"])
        difference = float(np.max(np.abs(restored - observed["prediction_log_rv"].to_numpy())))
        max_prediction_difference = max(max_prediction_difference, difference)
        np.testing.assert_allclose(restored, observed["prediction_log_rv"], rtol=1e-11, atol=1e-11)
losses = add_losses(prediction).group_by("ts_code").agg(pl.col("qlike", "log_mse").mean())
result = {"status": "passed", "run": str(args.run), "model": manifest["model"], "scheme": manifest["scheme"],
          "task": manifest["task"], "rows": prediction.height, "stocks": len(members), "windows": len(windows),
          "bounded": bool(manifest["bounded"]), "stock_equal_qlike": float(losses["qlike"].mean()),
          "stock_equal_log_mse": float(losses["log_mse"].mean()), "max_beta_difference": max_beta_difference,
          "max_prediction_difference": max_prediction_difference,
          "checks": ["unique keys", "finite predictions", "canonical next-day labels", "daily zero mask",
                     "input hashes", "independent OLS refit", "restored predictions"]}
atomic_json(result, args.run / "validation.json")
print(json.dumps(result))
