from pathlib import Path
import polars as pl

ROOT=Path("artifacts/research_v2")
def main():
    source=pl.read_parquet(ROOT / "reports/experiment_summary.parquet")
    out=(source.filter((pl.col("pool")=="liquid100") & pl.col("model").is_in(["har","ols","lasso","xgboost"]))
         .sort("horizon_minutes","model","scheme","test_year"))
    expected=3*4*3*5
    if out.height != expected: raise SystemExit(f"incomplete Liquid100 model matrix: {out.height}/{expected}")
    out.write_csv(ROOT / "reports/liquid100_full_model_matrix.csv")
    primary=(out.filter(pl.col("test_year")<=2025).group_by("horizon_minutes","model","scheme")
             .agg(pl.col("n").sum().alias("n"),pl.col("log_mse").mean().alias("mean_annual_log_mse"),pl.col("qlike").mean().alias("mean_annual_qlike"))
             .sort("horizon_minutes","model","scheme"))
    primary.write_csv(ROOT / "reports/liquid100_full_model_primary.csv")
    print({"matrix_rows":out.height,"primary_rows":primary.height})
if __name__=="__main__":main()
