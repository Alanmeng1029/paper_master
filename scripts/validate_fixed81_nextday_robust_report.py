"""Independently validate Table 6 summary, MCS and realized utility."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from intraday_volatility.evaluation import add_losses, align_predictions, daily_losses, model_confidence_set
from intraday_volatility.io import atomic_json


ROOT = Path("artifacts/research_v3_author")
REPORT = ROOT / "reports_current/nextday_robustness"
TASKS = ("daily2daily", "intraday10m2daily", "intraday30m2daily", "intraday60m2daily")
MODELS = ("shar", "harq")
SCHEMES = ("single", "universal", "augmented")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(path: Path) -> tuple[pl.DataFrame, dict]:
    frame = add_losses(pl.read_parquet(path))
    error = frame["target_log_rv"].to_numpy() - frame["prediction_log_rv"].to_numpy()
    ratio = np.exp(error / 2.0)
    # Algebraically independent form of Equation (21) for SR=.4, gamma=2.
    utility = 4.0 * (2.0 * ratio - np.square(ratio))
    if not np.isfinite(utility).all():
        raise ValueError("nonfinite independent robustness RU")
    frame = frame.with_columns(pl.Series("ru_percent", utility))
    stocks = frame.group_by("ts_code").agg(pl.col("qlike", "log_mse", "ru_percent").mean())
    return frame, {
        "rows": frame.height,
        "stock_equal_qlike": float(stocks["qlike"].mean()),
        "stock_equal_log_mse": float(stocks["log_mse"].mean()),
        "stock_equal_ru_percent": float(stocks["ru_percent"].mean()),
    }


def main() -> None:
    manifest = json.loads((REPORT / "manifest.json").read_text())
    if manifest.get("table6_cells") != 24:
        raise ValueError("wrong Table 6 inventory")
    for raw, expected in manifest["inputs"].items():
        if digest(Path(raw)) != expected:
            raise ValueError(f"changed report input: {raw}")
    summary = pl.read_csv(REPORT / "summary.csv")
    if summary.height != 25 or summary.unique(["task", "model", "scheme"]).height != 25:
        raise ValueError("wrong robustness summary inventory")
    frames = {}
    max_difference = 0.0
    for row in summary.iter_rows(named=True):
        if row["model"] == "sarima":
            run = ROOT / "experiments_fixed81_nextday/task=daily2daily/model=sarima/scheme=single"
        else:
            run = ROOT / "experiments_fixed81_nextday" / f"task={row['task']}" / f"model={row['model']}" / f"scheme={row['scheme']}"
        frame, actual = summarize(run / "predictions.parquet")
        if row["model"] != "sarima":
            frames[(row["task"], row["model"], row["scheme"])] = frame
        for key, value in actual.items():
            difference = abs(float(row[key]) - value)
            max_difference = max(max_difference, difference)
            np.testing.assert_allclose(float(row[key]), value, rtol=1e-12, atol=1e-12)
    for task in TASKS:
        candidates = {
            f"{model}_{scheme}": frames[(task, model, scheme)]
            for model in MODELS
            for scheme in SCHEMES
        }
        names = sorted(candidates)
        aligned, alignment = align_predictions(candidates, keys=["trade_date", "ts_code"])
        losses = daily_losses(aligned, names)
        expected = model_confidence_set(
            losses.select([f"{name}__qlike" for name in names]).to_numpy(),
            names,
            size=0.05,
            reps=5000,
            block_size=5,
            seed=42,
        )
        expected["alignment"] = alignment
        observed = json.loads((REPORT / f"mcs_{task}.json").read_text())
        if observed != json.loads(json.dumps(expected)):
            raise ValueError(f"MCS reproduction differs for {task}")
    result = {
        "status": "passed",
        "table6_cells": 24,
        "summary_candidates_including_sarima": 25,
        "max_summary_difference": max_difference,
        "checks": ["input hashes", "statistical losses", "independent algebraic RU", "per-task MCS"],
    }
    atomic_json(result, REPORT / "validation.json")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
