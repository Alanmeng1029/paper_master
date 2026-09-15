"""Independently validate the full Intraday2Daily summary and realized utility."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl


ROOT = Path("artifacts/research_v3_author")
REPORT = ROOT / "reports_current/intraday2daily_full"
SUMMARY = REPORT / "summary.csv"
MANIFEST = REPORT / "manifest.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


manifest = json.loads(MANIFEST.read_text())
if manifest.get("runs") != 45 or manifest.get("defined_cells") != 45 or manifest.get("paper_cells") != 48:
    raise ValueError("unexpected Intraday2Daily matrix dimensions")
for raw_path, expected in manifest["inputs"].items():
    path = Path(raw_path)
    if not path.is_file() or digest(path) != expected:
        raise ValueError(f"input hash mismatch: {path}")

reported = pl.read_csv(SUMMARY).sort(["task", "model", "scheme"])
if reported.height != 45 or reported.unique(["task", "model", "scheme"]).height != 45:
    raise ValueError("summary does not contain 45 unique defined cells")

recomputed = []
for row in reported.select("task", "model", "scheme").iter_rows(named=True):
    prediction_path = (
        ROOT
        / "experiments_fixed81_nextday"
        / f'task={row["task"]}'
        / f'model={row["model"]}'
        / f'scheme={row["scheme"]}'
        / "predictions.parquet"
    )
    frame = pl.read_parquet(prediction_path)
    if frame.height != 87_388 or frame.unique(["trade_date", "ts_code"]).height != 87_388:
        raise ValueError(f"prediction-key failure: {prediction_path}")
    error = frame["target_log_rv"].to_numpy() - frame["prediction_log_rv"].to_numpy()
    with np.errstate(over="raise", invalid="raise"):
        qlike = np.expm1(error) - error
        log_mse = error**2
        ru = 100.0 * (0.4**2 / 2.0 * np.exp(error / 2.0) - 0.4**2 / 4.0 * np.exp(error))
    if not np.isfinite(np.column_stack([qlike, log_mse, ru])).all():
        raise ValueError(f"nonfinite independently recomputed metric: {prediction_path}")
    stocks = (
        frame.select("ts_code")
        .with_columns(
            pl.Series("qlike", qlike),
            pl.Series("log_mse", log_mse),
            pl.Series("ru_percent", ru),
        )
        .group_by("ts_code")
        .agg(pl.col("qlike", "log_mse", "ru_percent").mean())
    )
    recomputed.append(
        {
            **row,
            "stock_equal_qlike": float(stocks["qlike"].mean()),
            "stock_median_qlike": float(stocks["qlike"].median()),
            "stock_p90_qlike": float(stocks["qlike"].quantile(0.9)),
            "stock_equal_log_mse": float(stocks["log_mse"].mean()),
            "stock_equal_ru_percent": float(stocks["ru_percent"].mean()),
        }
    )

check = pl.DataFrame(recomputed).sort(["task", "model", "scheme"])
for column in (
    "stock_equal_qlike",
    "stock_median_qlike",
    "stock_p90_qlike",
    "stock_equal_log_mse",
    "stock_equal_ru_percent",
):
    np.testing.assert_allclose(reported[column].to_numpy(), check[column].to_numpy(), rtol=1e-12, atol=1e-13)

perfect_ru = 100.0 * (0.4**2 / 2.0 - 0.4**2 / 4.0)
if not np.isclose(perfect_ru, 4.0, rtol=0.0, atol=1e-15):
    raise AssertionError("independent perfect-forecast RU anchor must equal 4 percent")

validation = {
    "status": "passed",
    "runs": 45,
    "rows_per_run": 87_388,
    "perfect_forecast_ru_percent": perfect_ru,
    "checks": [
        "report input hashes",
        "45 unique defined cells",
        "common prediction-key count",
        "independent QLIKE and log-MSE recomputation",
        "independent Equation-21 RU recomputation",
        "stock-equal aggregation",
    ],
}
(REPORT / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
print(json.dumps(validation))
