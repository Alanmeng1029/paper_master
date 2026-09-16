"""Report daily ARIMA and SHAR/HARQ next-day robustness experiments."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from intraday_volatility.evaluation import (
    add_losses,
    align_predictions,
    block_bootstrap_ci,
    daily_losses,
    dm_test,
    model_confidence_set,
)
from intraday_volatility.io import atomic_json


ROOT = Path("artifacts/research_v3_author")
OUTPUT = ROOT / "reports_current/nextday_robustness"
TASKS = ("daily2daily", "intraday10m2daily", "intraday30m2daily", "intraday60m2daily")
MODELS = ("shar", "harq")
SCHEMES = ("single", "universal", "augmented")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_realized_utility(frame: pl.DataFrame, sharpe_ratio: float = 0.4, gamma: float = 2.0) -> pl.DataFrame:
    error = frame["target_log_rv"].to_numpy() - frame["prediction_log_rv"].to_numpy()
    with np.errstate(over="raise", invalid="raise"):
        utility = 100.0 * (
            sharpe_ratio**2 / gamma * np.exp(error / 2.0)
            - sharpe_ratio**2 / (2.0 * gamma) * np.exp(error)
        )
    if not np.isfinite(utility).all():
        raise ValueError("nonfinite robustness realized utility")
    return frame.with_columns(pl.Series("ru_percent", utility))


frames, summary, inputs = {}, [], {}
for task in TASKS:
    for model in MODELS:
        for scheme in SCHEMES:
            run = ROOT / "experiments_fixed81_nextday" / f"task={task}" / f"model={model}" / f"scheme={scheme}"
            manifest_path, validation_path, prediction_path = run / "manifest.json", run / "validation.json", run / "predictions.parquet"
            validation = json.loads(validation_path.read_text())
            if validation.get("status") != "passed" or validation.get("bounded"):
                raise ValueError(f"unvalidated robustness run: {run}")
            frame = add_realized_utility(add_losses(pl.read_parquet(prediction_path)))
            frames[(task, model, scheme)] = frame
            stocks = frame.group_by("ts_code").agg(pl.col("qlike", "log_mse", "ru_percent").mean())
            summary.append({"task": task, "model": model, "scheme": scheme, "rows": frame.height,
                            "stock_equal_qlike": float(stocks["qlike"].mean()),
                            "stock_equal_log_mse": float(stocks["log_mse"].mean()),
                            "stock_equal_ru_percent": float(stocks["ru_percent"].mean())})
            for path in (manifest_path, validation_path, prediction_path):
                inputs[str(path)] = sha256(path)

sarima_run = ROOT / "experiments_fixed81_nextday/task=daily2daily/model=sarima/scheme=single"
sarima_validation = json.loads((sarima_run / "validation.json").read_text())
if sarima_validation.get("status") != "passed" or sarima_validation.get("bounded"):
    raise ValueError("daily ARIMA supplement is unvalidated")
sarima = add_realized_utility(add_losses(pl.read_parquet(sarima_run / "predictions.parquet")))
sarima_stocks = sarima.group_by("ts_code").agg(pl.col("qlike", "log_mse", "ru_percent").mean())
summary.append({"task": "daily2daily", "model": "sarima", "scheme": "single", "rows": sarima.height,
                "stock_equal_qlike": float(sarima_stocks["qlike"].mean()),
                "stock_equal_log_mse": float(sarima_stocks["log_mse"].mean()),
                "stock_equal_ru_percent": float(sarima_stocks["ru_percent"].mean())})
for name in ("manifest.json", "validation.json", "predictions.parquet"):
    inputs[str(sarima_run / name)] = sha256(sarima_run / name)

tests = []
for model in MODELS:
    for scheme in SCHEMES:
        daily = frames[("daily2daily", model, scheme)]
        for task in TASKS[1:]:
            pair, alignment = align_predictions({"daily": daily, "intraday": frames[(task, model, scheme)]},
                                                keys=["trade_date", "ts_code"])
            day = daily_losses(pair, ["daily", "intraday"])
            difference = day["daily__qlike"].to_numpy() - day["intraday__qlike"].to_numpy()
            tests.append({"model": model, "scheme": scheme, "intraday_task": task,
                          "difference": "daily2daily_minus_intraday2daily", "positive_favors": "intraday",
                          "aligned_rows": alignment["common_rows"], **dm_test(difference, bandwidth=5),
                          "block_bootstrap_95pct": block_bootstrap_ci(difference, block_length=5, reps=5000, seed=42)})

OUTPUT.mkdir(parents=True, exist_ok=True)
mcs_by_task = {}
for task in TASKS:
    candidates = {
        f"{model}_{scheme}": frames[(task, model, scheme)]
        for model in MODELS
        for scheme in SCHEMES
    }
    names = sorted(candidates)
    aligned, alignment = align_predictions(candidates, keys=["trade_date", "ts_code"])
    day = daily_losses(aligned, names)
    mcs = model_confidence_set(
        day.select([f"{name}__qlike" for name in names]).to_numpy(),
        names,
        size=0.05,
        reps=5000,
        block_size=5,
        seed=42,
    )
    mcs["alignment"] = alignment
    mcs_by_task[task] = mcs
    atomic_json(mcs, OUTPUT / f"mcs_{task}.json")

summary_frame = pl.DataFrame(summary).sort(["task", "stock_equal_qlike"])
summary_frame.write_csv(OUTPUT / "summary.csv")
atomic_json(tests, OUTPUT / "paired_tests.json")
atomic_json({"asset": "fixed81_nextday_robustness", "provenance": "paper supplement; no author scripts",
             "weighting": "mean OOS observations within stock, then equal stock weights",
             "dm": "daily stock-equal QLIKE, Bartlett HAC bandwidth 5 days",
             "bootstrap": "circular five-day blocks, 5000 draws, seed42",
             "mcs": "per task; daily stock-equal QLIKE; range statistic; circular five-day blocks; 5000 draws; seed42; size 0.05",
             "realized_utility": "Equation 21; SR 0.4; gamma 2; percentage of wealth; stock equal; no transaction costs",
             "table6_cells": 24, "inputs": inputs,
             "script_hash": sha256(Path(__file__))}, OUTPUT / "manifest.json")
lines = ["# Next-day SARIMA, SHAR and HARQ supplement", "",
         "All runs use the canonical next-complete-day RV label and daily zero mask. SHAR/HARQ have 81 stocks, five windows and 87,388 predictions per candidate. The paper's daily SARIMA entry is ARIMA(1,1,1) under Single. No author scripts exist for these models.", "",
         "| Task | Model | Scheme | Stock-equal QLIKE | Stock-equal log MSE | RU (%) |", "|---|---|---|---:|---:|---:|"]
for row in summary_frame.iter_rows(named=True):
    lines.append(f'| {row["task"]} | {row["model"]} | {row["scheme"]} | {row["stock_equal_qlike"]:.6f} | {row["stock_equal_log_mse"]:.6f} | {row["stock_equal_ru_percent"]:.6f} |')
lines.extend(["", "## Model confidence sets", ""])
for task in TASKS:
    lines.append(f"- {task}: {', '.join(mcs_by_task[task]['included'])}")
lines.extend(["", "Traditional daily HARQ is competitive, but every intraday SHAR/HARQ candidate has a much larger QLIKE than its Daily2Daily counterpart. As with intraday OLS/HAR/LASSO, a small number of extreme low forecasts dominate QLIKE. No test rows or forecasts are clipped after prediction. Paired DM and block-bootstrap results are stored in paired_tests.json.", "", "RU uses Equation (21), SR=0.4 and gamma=2 without transaction costs. RU-TC remains unavailable because bid/ask spreads are absent.", ""])
(OUTPUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
print(json.dumps({"output": str(OUTPUT), "candidates": len(summary), "paired_tests": len(tests)}))
