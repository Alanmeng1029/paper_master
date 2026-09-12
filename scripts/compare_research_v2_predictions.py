"""Paired loss comparison using day clusters, HAC inference and block bootstrap."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
import statsmodels.api as sm


KEYS = ["trade_date", "ts_code", "session", "time_block", "origin_minute_index", "target_end_minute_index"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", type=Path, required=True, help="Benchmark prediction parquet")
    parser.add_argument("--right", type=Path, required=True, help="Challenger prediction parquet")
    parser.add_argument("--loss", choices=("qlike", "log_mse"), default="qlike")
    parser.add_argument("--bandwidth", type=int, default=5)
    parser.add_argument("--block-length", type=int, default=5)
    parser.add_argument("--replications", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    a = pl.read_parquet(args.left).select(KEYS + [args.loss]).rename({args.loss: "left"})
    b = pl.read_parquet(args.right).select(KEYS + [args.loss]).rename({args.loss: "right"})
    paired = a.join(b, on=KEYS, how="inner").with_columns((pl.col("right") - pl.col("left")).alias("difference"))
    if paired.height != a.height or paired.height != b.height:
        raise SystemExit("prediction keys differ; a paired comparison requires the same sample")
    days = paired.group_by("trade_date").agg(pl.col("difference").mean()).sort("trade_date")
    x = days["difference"].to_numpy()
    fit = sm.OLS(x, np.ones((x.size, 1))).fit(cov_type="HAC", cov_kwds={"maxlags": args.bandwidth})
    rng = np.random.default_rng(args.seed)
    blocks = [x[i:i + args.block_length] for i in range(0, x.size, args.block_length)]
    draws = np.empty(args.replications)
    for i in range(args.replications):
        sampled = np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])[:x.size]
        draws[i] = sampled.mean()
    print({"loss": args.loss, "prediction_rows": paired.height, "trading_days": x.size,
           "mean_challenger_minus_benchmark": float(x.mean()), "hac_t": float(fit.tvalues[0]),
           "hac_pvalue": float(fit.pvalues[0]), "bootstrap_ci_95": np.quantile(draws, [.025, .975]).tolist(),
           "bandwidth": args.bandwidth, "block_length": args.block_length, "replications": args.replications,
           "seed": args.seed})


if __name__ == "__main__":
    main()
