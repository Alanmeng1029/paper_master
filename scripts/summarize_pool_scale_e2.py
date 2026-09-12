"""Summarize matched E2 losses; negative differences favor union training."""
from __future__ import annotations
from pathlib import Path
import polars as pl

ROOT = Path("artifacts/research_v2")
KEYS = ["trade_date", "ts_code", "session", "time_block", "origin_minute_index", "target_end_minute_index", "horizon_minutes", "test_year"]


def main() -> None:
    rows = pl.read_parquet(sorted((ROOT / "experiments_e2").glob("horizon=*/test_year=*/predictions.parquet")))
    left = rows.filter(pl.col("training_pool") == "liquid100_train").select(KEYS + ["qlike", "log_mse"]).rename({"qlike": "liquid_qlike", "log_mse": "liquid_log_mse"})
    right = rows.filter(pl.col("training_pool") == "union_train").select(KEYS + ["qlike", "log_mse"]).rename({"qlike": "union_qlike", "log_mse": "union_log_mse"})
    paired = left.join(right, on=KEYS, how="inner").with_columns((pl.col("union_qlike") - pl.col("liquid_qlike")).alias("qlike_difference"), (pl.col("union_log_mse") - pl.col("liquid_log_mse")).alias("log_mse_difference"))
    if paired.height != left.height or paired.height != right.height:
        raise SystemExit("E2 keys differ between training pools")
    result = paired.group_by("horizon_minutes", "test_year").agg(pl.len().alias("n"), pl.col("qlike_difference").mean(), pl.col("log_mse_difference").mean()).sort("horizon_minutes", "test_year")
    result.write_csv(ROOT / "reports/e2_pool_scale_summary.csv")
    print({"paired_rows": paired.height, "summary_rows": result.height})


if __name__ == "__main__": main()
