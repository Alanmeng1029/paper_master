"""Compare audited Daily2Daily and 30-minute Intraday2Daily core models."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from intraday_volatility.evaluation import add_losses, align_predictions, block_bootstrap_ci, daily_losses, dm_test
from intraday_volatility.io import atomic_json


ROOT = Path("artifacts/research_v3_author")
OUTPUT = ROOT / "reports_current/nextday_core_30m"
TASKS = ("daily2daily", "intraday30m2daily")
SCHEMES = ("single", "universal", "augmented")
MODEL_SCHEMES = {
    "ols": SCHEMES,
    "har": SCHEMES,
    "lasso": ("single", "universal"),
    "mlp": ("universal", "augmented"),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


frames = {}
inputs = {}
for task in TASKS:
    for model, schemes in MODEL_SCHEMES.items():
      for scheme in schemes:
        run = ROOT / "experiments_fixed81_nextday" / f"task={task}" / f"model={model}" / f"scheme={scheme}"
        manifest_path, validation_path, prediction_path = (run / "manifest.json", run / "validation.json", run / "predictions.parquet")
        if not all(path.is_file() for path in (manifest_path, validation_path, prediction_path)):
            raise SystemExit(f"incomplete next-day core-model run: {run}")
        manifest = json.loads(manifest_path.read_text())
        validation = json.loads(validation_path.read_text())
        if manifest.get("bounded") or validation.get("status") != "passed" or validation.get("bounded"):
            raise ValueError(f"unvalidated or bounded run: {run}")
        frame = add_losses(pl.read_parquet(prediction_path))
        frames[(task, model, scheme)] = frame
        for path in (manifest_path, validation_path, prediction_path):
            inputs[str(path)] = sha256(path)

# All six candidates must use exactly the same forecast keys and labels.
aligned, alignment = align_predictions(
    {f"{task}_{model}_{scheme}": frame for (task, model, scheme), frame in frames.items()}, keys=["trade_date", "ts_code"])

summary = []
worst = []
for (task, model, scheme), frame in frames.items():
    stocks = (frame.group_by("ts_code").agg(pl.len().alias("oos_rows"), pl.col("qlike", "log_mse").mean(),
                                                   pl.col("qlike").max().alias("max_point_qlike"))
              .sort("qlike", descending=True))
    summary.append({"task": task, "model": model, "scheme": scheme, "rows": frame.height, "stocks": stocks.height,
                    "stock_equal_qlike": float(stocks["qlike"].mean()),
                    "stock_median_qlike": float(stocks["qlike"].median()),
                    "stock_p90_qlike": float(stocks["qlike"].quantile(.9)),
                    "worst_stock": stocks["ts_code"][0], "worst_stock_qlike": float(stocks["qlike"][0]),
                    "stock_equal_log_mse": float(stocks["log_mse"].mean())})
    worst.extend(frame.with_columns(pl.lit(task).alias("task"), pl.lit(model).alias("model"), pl.lit(scheme).alias("scheme"),
                                    (pl.col("target_log_rv") - pl.col("prediction_log_rv")).alias("log_error"))
                 .sort("qlike", descending=True).head(100)
                 .select("task", "model", "scheme", "trade_date", "target_trade_date", "ts_code", "window",
                         "target_log_rv", "prediction_log_rv", "log_error", "qlike", "log_mse").to_dicts())

zero_frames = []
observation_root = ROOT / "observations_fixed81_zero_flags/horizon=30"
for path in sorted(observation_root.glob("stock=*/observations.parquet")):
    zero_frames.append(pl.read_parquet(path, columns=["trade_date", "ts_code", "rv_zero_before_clip"]).group_by(
        "trade_date", "ts_code").agg(pl.col("rv_zero_before_clip").sum().alias("zero_intraday_slots")))
zero_counts = pl.concat(zero_frames)
zero_strata = []
for model, schemes in MODEL_SCHEMES.items():
  for scheme in schemes:
    joined = frames[("intraday30m2daily", model, scheme)].join(zero_counts, on=["trade_date", "ts_code"], how="left", validate="m:1")
    if joined["zero_intraday_slots"].null_count():
        raise ValueError("missing 30-minute zero-slot count")
    grouped = (joined.group_by("zero_intraday_slots")
               .agg(pl.len().alias("rows"), pl.col("qlike").mean().alias("mean_qlike"),
                    pl.col("qlike").median().alias("median_qlike"), pl.col("log_mse").mean().alias("mean_log_mse"))
               .sort("zero_intraday_slots"))
    zero_strata.extend(grouped.with_columns(pl.lit(model).alias("model"), pl.lit(scheme).alias("scheme")).select(
        "model", "scheme", "zero_intraday_slots", "rows", "mean_qlike", "median_qlike", "mean_log_mse").to_dicts())

task_tests = []
for model, schemes in MODEL_SCHEMES.items():
  for scheme in schemes:
    pair, _ = align_predictions({"daily": frames[("daily2daily", model, scheme)],
                                 "intraday30m": frames[("intraday30m2daily", model, scheme)]}, keys=["trade_date", "ts_code"])
    day = daily_losses(pair, ["daily", "intraday30m"])
    difference = day["daily__qlike"].to_numpy() - day["intraday30m__qlike"].to_numpy()
    test = dm_test(difference, bandwidth=5)
    task_tests.append({"model": model, "scheme": scheme, "difference": "daily2daily_minus_intraday30m2daily",
                       "negative_favors": "daily2daily", **test,
                       "block_bootstrap_95pct": block_bootstrap_ci(difference, block_length=5, reps=5000, seed=42)})

OUTPUT.mkdir(parents=True, exist_ok=True)
pl.DataFrame(summary).sort(["task", "stock_equal_qlike"]).write_csv(OUTPUT / "summary.csv")
pl.DataFrame(worst).sort(["task", "model", "scheme", "qlike"], descending=[False, False, False, True]).write_csv(OUTPUT / "worst_predictions.csv")
pl.DataFrame(zero_strata).write_csv(OUTPUT / "intraday_zero_slot_strata.csv")
atomic_json(task_tests, OUTPUT / "paired_tests.json")
atomic_json({"asset": "fixed81_nextday_core_30m", "candidate_set": [f"{task}_{model}_{scheme}" for task in TASKS for model, schemes in MODEL_SCHEMES.items() for scheme in schemes],
             "alignment": alignment, "summary_weighting": "mean over OOS observations within stock, then equal stock weights",
             "paired_test": "daily stock-equal loss; DM Bartlett HAC bandwidth 5 days; circular five-day block bootstrap 5000 draws seed42",
             "inputs": inputs, "script_hash": sha256(Path(__file__))}, OUTPUT / "manifest.json")
lines = ["# Daily2Daily versus 30-minute Intraday2Daily: core models", "",
         "All twenty runs use the same 87,388 forecast keys and next-day daily-RV labels. Each run passed its independent input, prediction, zero-mask, embargo, and model-restoration checks. LASSO retains its native rolling-800-day, update-60-day schedule; other models use five expanding windows.", "",
         "| Task | Model | Scheme | Stock-equal QLIKE | Median stock QLIKE | P90 stock QLIKE | Stock-equal log MSE |",
         "|---|---|---|---:|---:|---:|---:|"]
for row in sorted(summary, key=lambda item: (item["task"], item["stock_equal_qlike"])):
    lines.append(f'| {row["task"]} | {row["model"]} | {row["scheme"]} | {row["stock_equal_qlike"]:.6f} | {row["stock_median_qlike"]:.6f} | {row["stock_p90_qlike"]:.6f} | {row["stock_equal_log_mse"]:.6f} |')
lines.extend(["", "The 30-minute OLS, HAR, and LASSO forecasts have extreme QLIKE tails. The zero-slot CSV shows how retained zero intraday inputs relate to this failure; no test-period clipping or row removal is applied. MLP avoids that failure: its 30-minute Universal QLIKE is slightly lower than Daily2Daily Universal, while Augmented is also slightly lower than its Daily2Daily counterpart. Statistical significance is reported in paired_tests.json.", ""])
(OUTPUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
print(json.dumps({"output": str(OUTPUT), "alignment": alignment, "summary": summary, "paired_tests": task_tests}))
