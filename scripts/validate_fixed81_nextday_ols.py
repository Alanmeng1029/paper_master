"""Independent key, target, eligibility, and boundary checks for next-day OLS."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl
import yaml

from intraday_volatility.fixed81_nextday import nextday_fitting_windows
from intraday_volatility.io import atomic_json


parser = argparse.ArgumentParser()
parser.add_argument("run", type=Path)
parser.add_argument("--config", type=Path, default=Path("configs/author_v3.yaml"))
args = parser.parse_args()

manifest = json.loads((args.run / "manifest.json").read_text())
if manifest.get("model") != "ols" or manifest.get("target") != "next_complete_daily_log_rv":
    raise SystemExit("not an OLS next-day run")
config = yaml.safe_load(args.config.read_text())
project = args.config.resolve().parent.parent
root = project / config["artifact_root"]
input_root = root / "nextday_fixed81" / f"task={manifest['task']}"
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
for stock_path in sorted(input_root.glob("stock=*/rows.parquet"))[: int(manifest["fixed_members"])]:
    rows = pl.read_parquet(stock_path)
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
atomic_json({"status": "passed", "run": str(args.run), "rows": prediction.height,
             "windows": len(windows), "checks": ["unique keys", "finite predictions", "canonical labels", "daily zero mask", "next-day embargo"]}, args.run / "validation.json")
print(json.dumps({"status": "passed", "rows": prediction.height}))
