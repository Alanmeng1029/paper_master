"""Main preregistered HAR tests across complete annual OOS windows."""
from pathlib import Path
import numpy as np
import polars as pl
import statsmodels.api as sm

ROOT = Path("artifacts/research_v2/experiments/pool=union/horizon=30/model=har")
KEYS=["trade_date","ts_code","session","time_block","origin_minute_index","target_end_minute_index"]

def loss(scheme, year):
    return pl.read_parquet(ROOT / f"scheme={scheme}/test_year={year}/predictions.parquet").select(KEYS+["qlike"])

def compare(left, right, year, label):
    a=loss(left,year).rename({"qlike":"left"}); b=loss(right,year).rename({"qlike":"right"})
    x=a.join(b,on=KEYS,how="inner").with_columns((pl.col("right")-pl.col("left")).alias("d")).group_by("trade_date").agg(pl.col("d").mean()).sort("trade_date")["d"].to_numpy()
    fit=sm.OLS(x,np.ones((x.size,1))).fit(cov_type="HAC",cov_kwds={"maxlags":5})
    rng=np.random.default_rng(42); blocks=[x[i:i+5] for i in range(0,x.size,5)]; draws=[]
    for _ in range(5000): draws.append(np.concatenate([blocks[i] for i in rng.integers(0,len(blocks),len(blocks))])[:x.size].mean())
    return {"comparison":label,"test_year":year,"days":x.size,"mean_difference":x.mean(),"hac_pvalue":fit.pvalues[0],"bootstrap_ci_low":np.quantile(draws,.025),"bootstrap_ci_high":np.quantile(draws,.975)}

def main():
    rows=[]
    for year in range(2022,2026):
        rows.append(compare("single","universal",year,"universal_minus_single"))
        rows.append(compare("universal","augmented",year,"augmented_minus_universal"))
    out=pl.DataFrame(rows).sort("comparison","test_year")
    out.write_csv(Path("artifacts/research_v2/reports/main_har_tests_2022_2025.csv"))
    print({"tests":out.height})
if __name__=="__main__": main()
