"""E0: monthly intraday volatility commonality from parity-validated Rust features."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--research-root", type=Path, default=Path("artifacts/research_v2"))
    parser.add_argument("--pools", nargs="+", default=["csi300", "csi500", "union", "liquid100"])
    parser.add_argument("--horizons", nargs="+", type=int, default=[10, 30, 60])
    args = parser.parse_args()
    records: list[dict[str, object]] = []
    for pool in args.pools:
        for horizon in args.horizons:
            path = args.research_root / "features_rust" / f"pool={pool}" / f"horizon={horizon}" / "features.parquet"
            frame = (pl.scan_parquet(path).filter(pl.col("market_coverage") >= .8)
                     .with_columns(pl.col("trade_date").dt.strftime("%Y-%m").alias("month"))
                     .select("month", "ts_code", "session", "time_block", "log_rv", "market_loo_current").collect())
            for keys, group in frame.group_by(["month", "ts_code"]):
                x = group["market_loo_current"].to_numpy()
                y = group["log_rv"].to_numpy()
                keep = np.isfinite(x) & np.isfinite(y)
                if keep.sum() < 30:
                    continue
                xx, yy = x[keep], y[keep]
                design = np.column_stack((np.ones(xx.size), xx))
                coefficient, *_ = np.linalg.lstsq(design, yy, rcond=None)
                residual = yy - design @ coefficient
                total = np.sum((yy - yy.mean()) ** 2)
                r2 = np.nan if total <= np.finfo(float).eps else 1 - np.sum(residual ** 2) / total
                records.append({"pool": pool, "horizon_minutes": horizon, "month": keys[0], "ts_code": keys[1],
                                "n": int(keep.sum()),
                                "market_beta": float(coefficient[1]), "r_squared": float(r2)})
    schema = {"pool": pl.String, "horizon_minutes": pl.Int64, "month": pl.String, "ts_code": pl.String,
              "n": pl.Int64, "market_beta": pl.Float64, "r_squared": pl.Float64}
    output = pl.DataFrame(records, schema=schema).sort(["pool", "horizon_minutes", "month", "ts_code"])
    root = args.research_root / "reports"
    root.mkdir(parents=True, exist_ok=True)
    output.write_parquet(root / "commonality_monthly.parquet", compression="zstd")
    output.write_csv(root / "commonality_monthly.csv")
    expected = pl.DataFrame({"pool": [pool for pool in args.pools for _ in args.horizons],
                             "horizon_minutes": [horizon for _ in args.pools for horizon in args.horizons]})
    summary = (output.group_by(["pool", "horizon_minutes"]).agg(pl.len().alias("regressions"),
               pl.col("r_squared").filter(pl.col("r_squared").is_finite()).mean().alias("mean_r_squared"),
               pl.col("market_beta").filter(pl.col("market_beta").is_finite()).mean().alias("mean_market_beta"))
               .join(expected, on=["pool", "horizon_minutes"], how="right")
               .with_columns(pl.col("regressions").fill_null(0),
                             pl.when(pl.col("regressions") > 0).then(pl.lit("estimated"))
                             .otherwise(pl.lit("insufficient_monthly_observations")).alias("status"))
               .sort(["pool", "horizon_minutes"]))
    summary.write_csv(root / "commonality_summary.csv")
    print({"regressions": output.height, "summary_rows": summary.height})


if __name__ == "__main__":
    main()
