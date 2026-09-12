"""Normalize prediction columns after adding a model with Float32 outputs."""
from __future__ import annotations

from pathlib import Path

import polars as pl

from intraday_volatility.io import atomic_parquet


def main() -> None:
    root = Path("artifacts/research_v2/experiments")
    rewritten = 0
    for path in root.glob("pool=*/horizon=*/model=*/scheme=*/test_year=*/predictions.parquet"):
        frame = pl.read_parquet(path)
        if frame.schema["prediction_log_rv"] != pl.Float64:
            atomic_parquet(frame.with_columns(pl.col("prediction_log_rv").cast(pl.Float64)), path)
            rewritten += 1
    print({"rewritten": rewritten})


if __name__ == "__main__":
    main()
