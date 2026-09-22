"""Static-industry contracts for the fixed81 extension experiment."""
from __future__ import annotations

from pathlib import Path

import polars as pl


KEYS = ["trade_date", "slot", "session", "time_block"]


def eligible_industry_members(
    members: pl.DataFrame, instruments: pl.DataFrame, minimum_size: int = 2
) -> pl.DataFrame:
    """Return fixed-universe stocks in industries large enough for LOO means."""
    if minimum_size < 2:
        raise ValueError("industry LOO requires at least two stocks")
    if members["ts_code"].n_unique() != members.height:
        raise ValueError("duplicate fixed-universe member")
    mapping = members.select("ts_code").join(
        instruments.select("ts_code", "industry"), on="ts_code", how="left", validate="1:1"
    )
    if mapping["industry"].null_count() or (mapping["industry"].str.strip_chars() == "").any():
        raise ValueError("missing industry classification")
    return (
        mapping.with_columns(pl.len().over("industry").alias("industry_size"))
        .filter(pl.col("industry_size") >= minimum_size)
        .sort("ts_code")
    )


def leave_one_out_industry_market(
    observations: dict[str, pl.DataFrame], mapping: pl.DataFrame
) -> dict[str, pl.DataFrame]:
    """Build one market-shaped LOO industry log-RV frame per target stock."""
    codes = mapping["ts_code"].to_list()
    if set(observations) != set(codes):
        raise ValueError("observation inventory differs from industry mapping")
    stacked = []
    for code in codes:
        frame = observations[code]
        if frame.select(KEYS).unique().height != frame.height:
            raise ValueError(f"duplicate observation grid: {code}")
        stacked.append(frame.select(*KEYS, "log_rv").with_columns(pl.lit(code).alias("ts_code")))
    panel = pl.concat(stacked).join(mapping.select("ts_code", "industry"), on="ts_code", validate="m:1")
    stats = panel.with_columns(
        pl.col("log_rv").sum().over(["industry", *KEYS]).alias("industry_sum"),
        pl.col("log_rv").count().over(["industry", *KEYS]).alias("industry_n"),
    )
    output = {}
    for code in codes:
        target = stats.filter(pl.col("ts_code") == code)
        if (target["industry_n"] < 2).any():
            raise ValueError(f"industry has no leave-one-out peer: {code}")
        output[code] = target.select(
            *KEYS,
            ((pl.col("industry_sum") - pl.col("log_rv")) / (pl.col("industry_n") - 1))
            .alias("market_log_rv"),
        )
    return output


def load_industry_mapping(root: Path, minimum_size: int = 2) -> pl.DataFrame:
    members = pl.read_parquet(root / "reference/fixed_universe/members.parquet")
    instruments = pl.read_parquet(root / "reference/instruments.parquet")
    return eligible_industry_members(members, instruments, minimum_size)
