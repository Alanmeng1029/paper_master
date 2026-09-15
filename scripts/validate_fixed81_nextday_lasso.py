"""Independently refit and validate fixed81 next-day LASSO predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.linear_model import Lasso
import yaml

from intraday_volatility.evaluation import add_losses
from intraday_volatility.fixed81_nextday import nextday_lasso_windows, predictor_columns
from intraday_volatility.io import atomic_json


def split(frame: pl.DataFrame, calendar: list, left: int, right: int) -> pl.DataFrame:
    selected = frame.filter(
        (pl.col("trade_date") >= calendar[left]) & (pl.col("trade_date") < calendar[right])
    )
    if selected.height != right - left:
        raise SystemExit("independent LASSO split has an incomplete grid")
    return selected.filter("sample_eligible")


parser = argparse.ArgumentParser()
parser.add_argument("run", type=Path)
parser.add_argument("--config", type=Path, default=Path("configs/author_v3.yaml"))
args = parser.parse_args()
manifest = json.loads((args.run / "manifest.json").read_text())
if manifest.get("model") != "lasso" or manifest.get("scheme") not in ("single", "universal"):
    raise SystemExit("not a supported next-day LASSO run")
for name, expected in manifest.get("inputs", {}).items():
    path = Path(name)
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise SystemExit(f"training input identity changed: {name}")
config = yaml.safe_load(args.config.read_text())
project = args.config.resolve().parent.parent
root = project / config["artifact_root"]
input_root = root / "nextday_fixed81" / f"task={manifest['task']}"
if json.loads((input_root / "validation.json").read_text()).get("status") != "passed":
    raise SystemExit("canonical next-day inputs are no longer validated")
members = pl.read_parquet(root / "reference/fixed_universe/members.parquet").sort("ts_code")["ts_code"].to_list()[:int(manifest["fixed_members"])]
frames = {code: pl.read_parquet(input_root / f"stock={code}" / "rows.parquet").sort("trade_date") for code in members}
columns = predictor_columns(next(iter(frames.values())), manifest["scheme"])
calendar = pl.read_parquet(root / "reference/trading_calendar.parquet").filter(pl.col("is_observed_market_day")).sort("trade_date")["trade_date"].to_list()
windows = list(nextday_lasso_windows(
    len(calendar), initial=int(config["initial_train_days"]), step=int(config["lasso_update_days"]),
    warmup=20, train_days=int(config["lasso_train_days"]),
))[:int(manifest["windows"])]
prediction = pl.read_parquet(args.run / "predictions.parquet")
models = json.loads((args.run / "models.json").read_text())["models"]
lookup = {(row["window"], row["ts_code"]): row for row in models}
expected_rows = []
max_coef_difference = 0.0
max_prediction_difference = 0.0
for window_index, window in enumerate(windows):
    groups = [[code] for code in members] if manifest["scheme"] == "single" else [members]
    for group in groups:
        train = pl.concat([split(frames[code], calendar, window["train_start"], window["train_end"]) for code in group])
        estimator = Lasso(alpha=float(config["lasso_alpha"]), tol=float(config["lasso_tol"]),
                          max_iter=int(config["lasso_max_iter"]), copy_X=False,
                          precompute=bool(manifest["gram_precompute"]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            estimator.fit(train.select(columns).to_numpy(), train["target_daily_log_rv"].to_numpy())
        stored = lookup[(window_index, group[0] if manifest["scheme"] == "single" else None)]
        if stored["features"] != columns or stored["stocks"] != group:
            raise SystemExit("stored LASSO feature order or stock group differs")
        coef = np.asarray(stored["coef"])
        max_coef_difference = max(max_coef_difference, float(np.max(np.abs(coef - estimator.coef_))),
                                  abs(float(stored["intercept"]) - float(estimator.intercept_)))
        np.testing.assert_allclose(coef, estimator.coef_, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(stored["intercept"], estimator.intercept_, rtol=1e-11, atol=1e-11)
        for code in group:
            test = split(frames[code], calendar, window["test_start"], window["test_end"])
            restored = estimator.predict(test.select(columns).to_numpy())
            observed = prediction.filter((pl.col("window") == window_index) & (pl.col("ts_code") == code)).sort("trade_date")
            difference = float(np.max(np.abs(restored - observed["prediction_log_rv"].to_numpy())))
            max_prediction_difference = max(max_prediction_difference, difference)
            np.testing.assert_allclose(restored, observed["prediction_log_rv"].to_numpy(), rtol=1e-11, atol=1e-11)
            expected_rows.append(test.select("trade_date", "target_trade_date", "ts_code", "target_daily_log_rv")
                                 .rename({"target_daily_log_rv": "target_log_rv"})
                                 .with_columns(pl.lit(window_index).alias("window")))
expected = pl.concat(expected_rows).sort(["trade_date", "ts_code"])
if not prediction.select(expected.columns).sort(["trade_date", "ts_code"]).equals(expected):
    raise SystemExit("prediction keys, labels, zero mask, or embargo differ from canonical inputs")
losses = add_losses(prediction).group_by("ts_code").agg(pl.col("qlike", "log_mse").mean())
report = {"status": "passed", "model": "lasso", "task": manifest["task"], "scheme": manifest["scheme"],
          "rows": prediction.height, "stocks": len(members), "windows": len(windows),
          "bounded": bool(manifest["bounded"]), "stock_equal_qlike": float(losses["qlike"].mean()),
          "stock_equal_log_mse": float(losses["log_mse"].mean()),
          "max_coef_difference": max_coef_difference, "max_prediction_difference": max_prediction_difference,
          "checks": ["input hashes", "unique canonical keys", "daily zero mask", "next-day embargo",
                     "rolling 800-day fits", "60-day updates", "independent LASSO refit", "restored predictions"]}
atomic_json(report, args.run / "validation.json")
print(json.dumps(report))
