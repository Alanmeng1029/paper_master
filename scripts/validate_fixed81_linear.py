"""Validate complete revised fixed81 linear predictions and report equal-stock loss."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from intraday_volatility.io import atomic_json

p = argparse.ArgumentParser()
p.add_argument("run", type=Path)
a = p.parse_args()
manifest = json.loads((a.run / "manifest.json").read_text())
windows = json.loads((a.run / "window_audit.json").read_text())
frame = pl.read_parquet(a.run / "predictions.parquet")
if manifest["bounded"] or manifest["fixed_members"] != 81:
    raise ValueError("not a full fixed81 run")
keys = ["ts_code", "trade_date", "session", "time_block"]
assert frame.height == frame.unique(keys).height
assert frame["window"].n_unique() == len(windows)
assert frame["ts_code"].n_unique() == 81
assert len(windows) == 5
assert windows[0]["train_rows_per_stock"] == 8000
for window in windows:
    subset = frame.filter(pl.col("window") == window["window"])
    counts = subset.group_by("ts_code").len()
    assert counts.height == 81
    assert counts["len"].to_list() == [window["test_rows_per_stock"]] * 81
delta = frame["target_log_rv"].to_numpy() - frame["prediction_log_rv"].to_numpy()
with np.errstate(over="raise", invalid="raise"):
    qlike = np.expm1(delta) - delta
    mse = delta ** 2
assert np.isfinite(qlike).all() and np.isfinite(mse).all()
stock_losses = frame.select("ts_code").with_columns(pl.Series("qlike", qlike), pl.Series("log_mse", mse)).group_by("ts_code").mean()
report = {"model": manifest["model"], "scheme": manifest["scheme"],
    "rows": frame.height, "stocks": 81, "windows":len(windows),
    "stock_equal_qlike":stock_losses["qlike"].mean(),
    "stock_equal_log_mse":stock_losses["log_mse"].mean(),
    "label_policy":"native author full-sample clipped log RV",
    "protocol":"20 full warmup days then 1000 full fitting days",
    "retrospective_preprocessing":True}
atomic_json(report,a.run/"validation.json")
print(json.dumps(report,ensure_ascii=False))
