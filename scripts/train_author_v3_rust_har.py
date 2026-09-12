"""Train HAR only from Rust-produced author-v3 feature files."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import polars as pl
from sklearn.linear_model import LinearRegression
import yaml

p = argparse.ArgumentParser()
p.add_argument("--config", type=Path, default=Path("configs/author_v3.yaml"))
p.add_argument("--pool", required=True); p.add_argument("--horizon", type=int, required=True)
p.add_argument("--scheme", choices=["single", "universal", "augmented"], required=True)
a = p.parse_args()
cfg = yaml.safe_load(a.config.read_text())
root = Path(cfg["artifact_root"])
feature_scheme = "augmented" if a.scheme == "augmented" else "universal"
features = root / "features_rust" / f"pool={a.pool}" / f"horizon={a.horizon}" / "model=har" / f"scheme={feature_scheme}"
manifest = json.loads((features / "manifest.json").read_text())
paths = sorted(features.glob("stock=*/features.parquet"))
if manifest["completed_stocks"] != len(paths): raise SystemExit("incomplete Rust feature cache")
calendar = pl.read_parquet(root / "reference/trading_calendar.parquet").filter(pl.col("is_observed_market_day")).sort("trade_date")["trade_date"].to_list()
initial, step = int(cfg["initial_train_days"]), int(cfg["update_days"])
out = []

def read(path: Path, start, end=None, *, target_before=None, member=False):
    q = pl.scan_parquet(path).filter(pl.col("trade_date") >= start)
    if end is not None: q = q.filter(pl.col("trade_date") < end)
    if target_before is not None: q = q.filter(pl.col("target_trade_date") < target_before)
    if member: q = q.filter(pl.col("is_member"))
    return q.collect()

for window, end in enumerate(range(initial, len(calendar), step)):
    test_end = min(len(calendar), end + step)
    train_start, train_end, test_start = calendar[0], calendar[end], calendar[end]
    test_finish = calendar[test_end] if test_end < len(calendar) else None
    if a.scheme in ("universal", "augmented"):
        train = pl.concat([read(x, train_start, train_end, target_before=test_start) for x in paths])
        fcols = sorted(c for c in train.columns if c.startswith("f_"))
        estimator = LinearRegression().fit(train.select(fcols).to_numpy(), train["target_log_rv"].to_numpy())
        for path in paths:
            test = read(path, test_start, test_finish, member=True)
            if test.height:
                out.append(test.select("trade_date","target_trade_date","ts_code","session","time_block","target_log_rv").with_columns(
                    pl.lit(a.pool).alias("pool"), pl.lit(a.horizon).alias("horizon_minutes"), pl.lit("har").alias("model"),
                    pl.lit(a.scheme).alias("scheme"), pl.lit(window).alias("window"),
                    pl.Series("prediction_log_rv", estimator.predict(test.select(fcols).to_numpy()))))
    else:
        for path in paths:
            train = read(path, train_start, train_end, target_before=test_start)
            test = read(path, test_start, test_finish, member=True)
            fcols = sorted(c for c in train.columns if c.startswith("f_"))
            if train.height >= len(fcols) + 2 and test.height:
                estimator = LinearRegression().fit(train.select(fcols).to_numpy(), train["target_log_rv"].to_numpy())
                out.append(test.select("trade_date","target_trade_date","ts_code","session","time_block","target_log_rv").with_columns(
                    pl.lit(a.pool).alias("pool"), pl.lit(a.horizon).alias("horizon_minutes"), pl.lit("har").alias("model"),
                    pl.lit(a.scheme).alias("scheme"), pl.lit(window).alias("window"),
                    pl.Series("prediction_log_rv", estimator.predict(test.select(fcols).to_numpy()))))
if not out: raise SystemExit("no predictions")
result = pl.concat(out).sort(["trade_date","ts_code","session","time_block"])
dest = root / "experiments_rust" / f"pool={a.pool}" / f"horizon={a.horizon}" / "model=har" / f"scheme={a.scheme}"
dest.mkdir(parents=True, exist_ok=True); result.write_parquet(dest / "predictions.parquet", compression="zstd")
(dest / "manifest.json").write_text(json.dumps({"feature_manifest": manifest, "rows": result.height, "symbols": result["ts_code"].n_unique(), "windows": result["window"].n_unique(), "trainer": "Python LinearRegression; features and labels from Rust"}, indent=2)+"\n")
print({"rows": result.height, "symbols": result["ts_code"].n_unique(), "windows": result["window"].n_unique()})
