"""E2: evaluate Liquid100 targets after training Universal HAR on Liquid100 or union."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from sklearn.linear_model import LinearRegression

from intraday_volatility.experiments_v2 import HAR, _valid, window
from intraday_volatility.io import atomic_parquet


ROOT = Path("artifacts/research_v2")
KEYS = ["trade_date", "ts_code", "session", "time_block", "origin_minute_index", "target_end_minute_index"]


def split(frame: pl.DataFrame, test_year: int) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    w = window(test_year)
    return (frame.filter(pl.col("trade_date").dt.year() <= w.train_end),
            frame.filter(pl.col("trade_date").dt.year() == w.validation_year),
            frame.filter(pl.col("trade_date").dt.year() == w.test_year))


def fit(train: pl.DataFrame, valid: pl.DataFrame, test: pl.DataFrame) -> np.ndarray:
    # HAR has no tuning hyperparameter.  Validation is retained for the same
    # information boundary as the rest of the matrix before train+valid refit.
    _ = valid.height
    model = LinearRegression().fit(pl.concat([train, valid]).select(HAR).to_numpy(), pl.concat([train, valid])["target_log_rv"].to_numpy())
    return model.predict(test.select(HAR).to_numpy())


def main() -> None:
    for horizon in (10, 30, 60):
        target = _valid(pl.read_parquet(ROOT / "features_rust" / "pool=liquid100" / f"horizon={horizon}" / "features.parquet").filter(pl.col("market_coverage") >= .8), HAR)
        union = _valid(pl.read_parquet(ROOT / "features_rust" / "pool=union" / f"horizon={horizon}" / "features.parquet").filter(pl.col("market_coverage") >= .8), HAR)
        for year in (2022, 2023, 2024, 2025, 2026):
            train_target, valid_target, test = split(target, year)
            eligible = (train_target.group_by("ts_code").len().filter(pl.col("len") >= max(252, 2 * (len(HAR) + 1)))
                        .join(valid_target.group_by("ts_code").agg(pl.col("trade_date").n_unique().alias("days")), on="ts_code")
                        .filter(pl.col("days") >= 20).select("ts_code"))
            test = test.join(eligible, on="ts_code")
            rows = []
            for label, source in (("liquid100_train", target), ("union_train", union)):
                train, valid, _ = split(source, year)
                predicted = fit(train, valid, test)
                rows.append(test.select(KEYS + ["target_log_rv"]).with_columns(pl.Series("prediction_log_rv", predicted, dtype=pl.Float64), pl.lit(label).alias("training_pool")))
            result = pl.concat(rows).with_columns(pl.lit(horizon).alias("horizon_minutes"), pl.lit(year).alias("test_year"),
                (pl.col("target_log_rv") - pl.col("prediction_log_rv")).pow(2).alias("log_mse"),
                (pl.col("target_log_rv").exp() / pl.col("prediction_log_rv").exp() - (pl.col("target_log_rv") - pl.col("prediction_log_rv")) - 1).alias("qlike"))
            destination = ROOT / "experiments_e2" / f"horizon={horizon}" / f"test_year={year}" / "predictions.parquet"
            atomic_parquet(result, destination)
            print({"horizon": horizon, "year": year, "rows_per_training_pool": test.height}, flush=True)


if __name__ == "__main__":
    main()
