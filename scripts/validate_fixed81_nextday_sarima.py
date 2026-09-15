"""Independently refit and restore the daily ARIMA(1,1,1) supplement."""
from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import yaml
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from intraday_volatility.evaluation import add_losses
from intraday_volatility.io import atomic_json


parser = argparse.ArgumentParser()
parser.add_argument("run", type=Path)
parser.add_argument("--config", type=Path, default=Path("configs/author_v3.yaml"))
parser.add_argument("--allow-bounded", action="store_true")
args = parser.parse_args()
manifest = json.loads((args.run / "manifest.json").read_text())
if manifest.get("model") != "sarima" or manifest.get("actual_daily_model") != "ARIMA(1,1,1)":
    raise SystemExit("run is not the daily paper ARIMA supplement")
if manifest.get("bounded") and not args.allow_bounded:
    raise SystemExit("bounded trial requires --allow-bounded")
for path, expected in manifest["inputs"].items():
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
        raise SystemExit(f"input hash changed: {path}")
config = yaml.safe_load(args.config.read_text())
root = args.config.resolve().parent.parent / config["artifact_root"]
input_root = root / "nextday_fixed81/task=daily2daily"
daily_root = root / "observations_fixed81_daily"
members = pl.read_parquet(root / "reference/fixed_universe/members.parquet").sort("ts_code")["ts_code"].to_list()[:manifest["fixed_members"]]
calendar = pl.read_parquet(root / "reference/trading_calendar.parquet").filter(pl.col("is_observed_market_day")).sort("trade_date")["trade_date"].to_list()
prediction = pl.read_parquet(args.run / "predictions.parquet").sort(["window", "ts_code", "trade_date"])
stored_models = json.loads((args.run / "models.json").read_text())["models"]
audit = json.loads((args.run / "sample_audit.json").read_text())
windows = audit["windows"]
lookup = {(entry["window"], entry["ts_code"]): entry for entry in stored_models}
if prediction.unique(["trade_date", "ts_code"]).height != prediction.height or not prediction["prediction_log_rv"].is_finite().all():
    raise SystemExit("invalid prediction keys or values")
max_param_difference = 0.0
max_prediction_difference = 0.0
refit_converged = 0
for code in members:
    daily = pl.read_parquet(daily_root / f"stock={code}" / "observations.parquet").sort("trade_date")
    rows = pl.read_parquet(input_root / f"stock={code}" / "rows.parquet").sort("trade_date")
    values = daily["daily_log_rv"].to_numpy()
    eligible = dict(zip(rows["trade_date"].to_list(), rows["sample_eligible"].to_list(), strict=True))
    target = dict(zip(rows["trade_date"].to_list(), rows["target_daily_log_rv"].to_list(), strict=True))
    for window_index, window in enumerate(windows):
        train_values = values[window["train_start"]:window["train_end"] + 1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            refit = ARIMA(train_values, order=(1, 1, 1), trend=None).fit()
        refit_converged += int(bool(refit.mle_retvals.get("converged", True)))
        stored = lookup[(window_index, code)]
        stored_params = np.asarray(stored["params"])
        difference = float(np.max(np.abs(refit.params - stored_params)))
        max_param_difference = max(max_param_difference, difference)
        np.testing.assert_allclose(refit.params, stored_params, rtol=1e-9, atol=1e-9)
        state = ARIMA(train_values, order=(1, 1, 1), trend=None).filter(stored_params)
        restored, targets, dates = [], [], []
        for origin in range(window["test_start"], window["test_end"]):
            state = state.extend([values[origin]])
            origin_date = calendar[origin]
            if eligible[origin_date]:
                restored.append(float(state.forecast(1)[0])); targets.append(target[origin_date]); dates.append(origin_date)
        observed = prediction.filter((pl.col("window") == window_index) & (pl.col("ts_code") == code)).sort("trade_date")
        np.testing.assert_array_equal(observed["trade_date"], dates)
        np.testing.assert_array_equal(observed["target_log_rv"], targets)
        difference = float(np.max(np.abs(observed["prediction_log_rv"].to_numpy() - np.asarray(restored))))
        max_prediction_difference = max(max_prediction_difference, difference)
        np.testing.assert_allclose(observed["prediction_log_rv"], restored, rtol=1e-10, atol=1e-10)
losses = add_losses(prediction).group_by("ts_code").agg(pl.col("qlike", "log_mse").mean())
result = {"status": "passed", "run": str(args.run), "model": "sarima", "actual_daily_model": "ARIMA(1,1,1)",
          "rows": prediction.height, "stocks": len(members), "windows": len(windows), "bounded": bool(manifest["bounded"]),
          "refit_converged": refit_converged, "fits": len(members) * len(windows),
          "max_param_difference": max_param_difference, "max_prediction_difference": max_prediction_difference,
          "stock_equal_qlike": float(losses["qlike"].mean()), "stock_equal_log_mse": float(losses["log_mse"].mean()),
          "checks": ["input hashes", "independent ARIMA refit", "stored-parameter Kalman filtering",
                     "one-step state updates", "canonical labels and zero mask", "restored predictions"]}
atomic_json(result, args.run / "validation.json")
print(json.dumps(result))
