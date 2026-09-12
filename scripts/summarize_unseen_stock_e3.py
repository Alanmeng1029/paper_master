from pathlib import Path
import polars as pl

ROOT = Path("artifacts/research_v2")
KEYS = ["trade_date", "ts_code", "session", "time_block", "origin_minute_index", "target_end_minute_index", "horizon_minutes", "test_year"]

def main() -> None:
    rows = pl.read_parquet(sorted((ROOT / "experiments_e3").glob("horizon=*/test_year=*/predictions.parquet")))
    a = rows.filter(pl.col("model") == "single_holdout").select(KEYS + ["qlike", "log_mse"]).rename({"qlike":"single_qlike", "log_mse":"single_log_mse"})
    b = rows.filter(pl.col("model") == "universal_holdout").select(KEYS + ["qlike", "log_mse"]).rename({"qlike":"universal_qlike", "log_mse":"universal_log_mse"})
    paired = a.join(b, on=KEYS, how="inner").with_columns((pl.col("universal_qlike")-pl.col("single_qlike")).alias("qlike_difference"), (pl.col("universal_log_mse")-pl.col("single_log_mse")).alias("log_mse_difference"))
    result = paired.group_by("horizon_minutes", "test_year").agg(pl.len().alias("n"), pl.col("qlike_difference").mean(), pl.col("log_mse_difference").mean()).sort("horizon_minutes", "test_year")
    result.write_csv(ROOT / "reports/e3_unseen_stock_summary.csv")
    print({"paired_rows": paired.height, "summary_rows": result.height})

if __name__ == "__main__": main()
