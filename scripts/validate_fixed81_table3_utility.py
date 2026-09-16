"""Independently recompute Table 3 realized utility from prediction files."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from intraday_volatility.io import atomic_json


ROOT = Path("artifacts/research_v3_author")
REPORT = ROOT / "reports_current/table3_utility"


def independent_ru(path: Path) -> tuple[int, int, float]:
    frame = pl.read_parquet(path, columns=["ts_code", "target_log_rv", "prediction_log_rv"])
    ratio = np.exp((frame["target_log_rv"].to_numpy() - frame["prediction_log_rv"].to_numpy()) / 2.0)
    # Algebraically independent form of Eq. (21) at SR=.4 and gamma=2.
    values = 4.0 * (2.0 * ratio - np.square(ratio))
    if not np.isfinite(values).all():
        raise ValueError("nonfinite independent RU")
    stocks = frame.select("ts_code").with_columns(pl.Series("ru", values)).group_by("ts_code").mean()
    return frame.height, stocks.height, float(stocks["ru"].mean())


def main() -> None:
    summary = pl.read_parquet(REPORT / "summary.parquet")
    if summary.unique(["frequency", "candidate"]).height != summary.height:
        raise ValueError("duplicate Table 3 utility cells")
    maximum_difference = 0.0
    for row in summary.iter_rows(named=True):
        model, scheme = row["candidate"].rsplit("_", 1)
        if row["frequency"] == "1d":
            prediction = ROOT / "experiments_fixed81_nextday/task=daily2daily" / f"model={model}" / f"scheme={scheme}" / "predictions.parquet"
        else:
            horizon = int(row["frequency"][:-1])
            report_manifest = json.loads(
                (ROOT / "reports_current" / f"horizon={horizon}" / "manifest.json").read_text()
            )
            candidates = [
                Path(raw_path)
                for raw_path in report_manifest["input_hashes"]
                if raw_path.endswith("/predictions.parquet")
                and f"model={model}" in raw_path
                and f"scheme={scheme}" in raw_path
            ]
            if len(candidates) != 1:
                raise ValueError(f"ambiguous next-block run for {row['frequency']} {row['candidate']}: {candidates}")
            prediction = candidates[0]
        count, stocks, utility = independent_ru(prediction)
        if count != row["rows"] or stocks != row["stocks"]:
            raise ValueError("Table 3 utility inventory mismatch")
        difference = abs(utility - row["stock_equal_ru_percent"])
        maximum_difference = max(maximum_difference, difference)
        np.testing.assert_allclose(utility, row["stock_equal_ru_percent"], rtol=1e-12, atol=1e-12)
    report = {
        "status": "passed",
        "completed_cells": summary.height,
        "max_ru_difference": maximum_difference,
        "perfect_forecast_ru_percent": 4.0,
        "checks": ["independent algebraic Eq. 21 recomputation", "prediction inventory", "stock-equal weighting"],
    }
    atomic_json(report, REPORT / "validation.json")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
