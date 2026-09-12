"""E3 HAR transfer: parameters trained on 80% stable-hash union stocks."""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
import polars as pl
from sklearn.linear_model import LinearRegression
from intraday_volatility.experiments_v2 import HAR, _valid, window
from intraday_volatility.io import atomic_parquet

ROOT = Path("artifacts/research_v2")
KEYS = ["trade_date", "ts_code", "session", "time_block", "origin_minute_index", "target_end_minute_index"]


def held(code: str) -> bool:
    return int.from_bytes(hashlib.sha256(code.encode()).digest()[:8], "big") % 10 >= 8


def main() -> None:
    for horizon in (10, 30, 60):
        frame = _valid(pl.read_parquet(ROOT / "features_rust/pool=union" / f"horizon={horizon}/features.parquet").filter(pl.col("market_coverage") >= .8), HAR)
        codes = frame["ts_code"].unique().to_list()
        held_codes = [code for code in codes if held(code)]
        train_codes = [code for code in codes if not held(code)]
        for year in (2022, 2023, 2024, 2025, 2026):
            destination = ROOT / "experiments_e3" / f"horizon={horizon}" / f"test_year={year}" / "predictions.parquet"
            if destination.exists():
                print({"horizon": horizon, "year": year, "status": "skip"}, flush=True)
                continue
            w = window(year)
            train = frame.filter((pl.col("trade_date").dt.year() <= w.train_end) & pl.col("ts_code").is_in(train_codes))
            valid = frame.filter((pl.col("trade_date").dt.year() == w.validation_year) & pl.col("ts_code").is_in(train_codes))
            test = frame.filter((pl.col("trade_date").dt.year() == year) & pl.col("ts_code").is_in(held_codes))
            eligible = (frame.filter(pl.col("trade_date").dt.year() <= w.train_end).group_by("ts_code").len().filter(pl.col("len") >= max(252, 2 * (len(HAR) + 1))).select("ts_code"))
            test = test.join(eligible, on="ts_code")
            universal = LinearRegression().fit(pl.concat([train, valid]).select(HAR).to_numpy(), pl.concat([train, valid])["target_log_rv"].to_numpy()).predict(test.select(HAR).to_numpy())
            records = [test.select(KEYS + ["target_log_rv"]).with_columns(pl.Series("prediction_log_rv", universal, dtype=pl.Float64), pl.lit("universal_holdout").alias("model"))]
            for code in test["ts_code"].unique().to_list():
                own_train = frame.filter((pl.col("trade_date").dt.year() <= w.train_end) & (pl.col("ts_code") == code))
                own_valid = frame.filter((pl.col("trade_date").dt.year() == w.validation_year) & (pl.col("ts_code") == code))
                own_test = test.filter(pl.col("ts_code") == code)
                if own_train.height >= max(252, 2 * (len(HAR) + 1)) and own_valid["trade_date"].n_unique() >= 20:
                    p = LinearRegression().fit(pl.concat([own_train, own_valid]).select(HAR).to_numpy(), pl.concat([own_train, own_valid])["target_log_rv"].to_numpy()).predict(own_test.select(HAR).to_numpy())
                    records.append(own_test.select(KEYS + ["target_log_rv"]).with_columns(pl.Series("prediction_log_rv", p, dtype=pl.Float64), pl.lit("single_holdout").alias("model")))
            result = pl.concat(records).with_columns(pl.lit(horizon).alias("horizon_minutes"), pl.lit(year).alias("test_year"), (pl.col("target_log_rv") - pl.col("prediction_log_rv")).pow(2).alias("log_mse"), (pl.col("target_log_rv").exp()/pl.col("prediction_log_rv").exp()-(pl.col("target_log_rv")-pl.col("prediction_log_rv"))-1).alias("qlike"))
            atomic_parquet(result, destination)
            print({"horizon": horizon, "year": year, "held_stocks": len(held_codes), "test_rows": test.height}, flush=True)


if __name__ == "__main__": main()
