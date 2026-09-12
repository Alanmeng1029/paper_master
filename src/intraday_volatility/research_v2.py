"""Corrected, versioned data layer for the formal volatility experiments.

The v1 commands deliberately remain untouched.  This module writes only below
``artifacts/research_v2`` and records enough timing information to establish
that every predictor was known at its prediction origin.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Iterable

import polars as pl

from .config import Settings
from .io import atomic_parquet, parquet_files, write_manifest

BAR_COLUMNS = ["ts_code", "datetime", "minute_index", "close", "volume_share", "amount_cny"]
HORIZONS = (10, 30, 60)


def _day_files(settings: Settings, day: date) -> list[Path]:
    return parquet_files(settings.source_root / "canonical" / "minute",
                         f"year={day:%Y}/month={day:%m}/trade_date={day.isoformat()}/*.parquet")


def _membership_intervals(members: pl.DataFrame) -> pl.DataFrame:
    """Turn dated constituent snapshots into half-open membership intervals.

    The source only offers snapshots.  This preserves that provenance rather
    than pretending to know intramonth changes; the manifest marks it legacy.
    """
    # Quant_Alpha's reconstructed source already carries authoritative-looking
    # interval columns.  Preserve them if present; only derive intervals from
    # snapshots for a source that lacks those columns.
    if {"effective_from", "effective_to"}.issubset(members.columns):
        return members.select("index_code", "ts_code", "effective_from", "effective_to").unique()
    dates = (members.select("index_code", "as_of_date").unique().sort(["index_code", "as_of_date"])
             .with_columns(pl.col("as_of_date").shift(-1).over("index_code").alias("effective_to")))
    return (members.join(dates, on=["index_code", "as_of_date"], validate="m:1")
     .rename({"as_of_date": "effective_from"})
     .select("index_code", "ts_code", "effective_from", "effective_to"))


def build_research_reference(settings: Settings) -> dict[str, int]:
    source = settings.source_root / "canonical" / "reference"
    files = parquet_files(source / "index_constituents", "year=*/*.parquet")
    snapshots = pl.read_parquet(files).filter(pl.col("index_code").is_in(settings.indices))
    intervals = _membership_intervals(snapshots)
    root = settings.research_v2 / "reference"
    atomic_parquet(intervals, root / "membership_intervals.parquet")
    atomic_parquet(pl.read_parquet(source / "observed_calendar.parquet"), root / "trading_calendar.parquet")
    atomic_parquet(pl.read_parquet(source / "instruments.parquet"), root / "instruments.parquet")
    write_manifest(root, asset="research_v2_reference", config={
        "membership_source": "legacy_snapshot_intervals", "indices": list(settings.indices),
        "status": "unverified_legacy_membership",
    }, inputs=files, rows=intervals.height,
       first_date=str(intervals["effective_from"].min()), last_date=str(intervals["effective_from"].max()))
    return {"snapshot_rows": snapshots.height, "interval_rows": intervals.height,
            "symbols": intervals["ts_code"].n_unique()}


def _returns(frame: pl.DataFrame) -> pl.DataFrame:
    """Adjacent close-to-close returns only; the two session anchors are null."""
    return (frame.sort(["ts_code", "minute_index"])
        .with_columns(pl.when(pl.col("minute_index") <= 120).then(pl.lit("AM"))
                      .otherwise(pl.lit("PM")).alias("session"))
        .with_columns(
            pl.col("close").shift(1).over(["ts_code", "session"]).alias("previous_close"),
            pl.col("minute_index").shift(1).over(["ts_code", "session"]).alias("previous_index"),
        ).with_columns(
            pl.when((pl.col("minute_index") - pl.col("previous_index") == 1)
                    & (pl.col("minute_index") != 0) & (pl.col("minute_index") != 121)
                    & (pl.col("close") > 0) & (pl.col("previous_close") > 0))
            .then((pl.col("close") / pl.col("previous_close")).log())
            .otherwise(None).alias("log_return")
        ))


def _intervals(returns: pl.DataFrame, day: date, floor: float) -> pl.DataFrame:
    """Clock-anchored intraday intervals; PM starts at index 121, never 122."""
    # 09:30 is only an opening anchor.  Keep 13:01 so the first PM interval
    # is explicitly 29 returns, but never materialize a synthetic AM block.
    returns = returns.filter(pl.col("minute_index") != 0)
    out: list[pl.DataFrame] = []
    for horizon in HORIZONS:
        b = returns.with_columns(
            pl.when(pl.col("session") == "AM").then((pl.col("minute_index") - 1) // horizon)
              .otherwise((pl.col("minute_index") - 121) // horizon)
              .cast(pl.Int16).alias("time_block")
        )
        grouped = (b.group_by(["ts_code", "session", "time_block"])
            .agg(pl.len().alias("n_observed_returns"),
                 pl.col("log_return").is_not_null().sum().alias("n_adjacent_returns"),
                 pl.col("log_return").pow(2).sum().alias("rv_1m"),
                 pl.col("minute_index").min().alias("first_minute_index"),
                 pl.col("minute_index").max().alias("last_minute_index"),
                 pl.col("amount_cny").sum().alias("amount_cny"),
                 pl.col("volume_share").sum().alias("volume_share"))
            .with_columns(pl.lit(horizon).cast(pl.Int16).alias("horizon_minutes"),
                          pl.lit(day).cast(pl.Date).alias("trade_date"))
            .with_columns((pl.col("n_adjacent_returns") == horizon).alias("is_complete"),
                          pl.col("rv_1m").clip(lower_bound=floor).log().alias("log_rv"),
                          (pl.col("rv_1m") <= floor).alias("is_at_floor"))
            .with_columns(
                # End of the completed observation; target begins at this time.
                pl.col("last_minute_index").alias("origin_minute_index"),
                (pl.col("last_minute_index") + horizon).alias("target_end_minute_index"),
            ))
        out.append(grouped)
    return pl.concat(out).sort(["horizon_minutes", "ts_code", "session", "time_block"])


def build_intervals(settings: Settings, start: date, end: date, *, replace: bool = False) -> dict[str, int]:
    root = settings.research_v2 / "intervals"
    calendar = pl.read_parquet(settings.research_v2 / "reference" / "trading_calendar.parquet").filter(
        (pl.col("trade_date") >= pl.lit(start)) & (pl.col("trade_date") <= pl.lit(end))
        & pl.col("is_observed_market_day"))
    processed = rows = 0
    source_files: list[Path] = []
    candidate_codes = set(pl.read_parquet(settings.research_v2 / "reference" / "membership_intervals.parquet")["ts_code"].to_list())
    for day in calendar["trade_date"].to_list():
        destination = root / f"year={day:%Y}" / f"trade_date={day.isoformat()}" / "intervals.parquet"
        if destination.exists() and not replace:
            continue
        files = _day_files(settings, day)
        if not files:
            continue
        # Build every historical candidate once.  Pool membership joins occur
        # later, so a new constituent retains its pre-entry feature history.
        bars = pl.read_parquet(files, columns=BAR_COLUMNS).filter(pl.col("ts_code").is_in(candidate_codes))
        clean = bars.filter((pl.col("close") > 0) & pl.col("minute_index").is_between(0, 240))
        output = _intervals(_returns(clean), day, settings.log_floor)
        atomic_parquet(output, destination)
        atomic_parquet(pl.DataFrame({"trade_date": [day], "raw_rows": [bars.height],
                                    "invalid_price_rows": [bars.height - clean.height],
                                    "duplicate_keys": [clean.height - clean.unique(["ts_code", "datetime"]).height]}),
                       root / "quality" / f"trade_date={day.isoformat()}" / "quality.parquet")
        processed += 1; rows += output.height; source_files.extend(files)
    if processed:
        write_manifest(root, asset="research_v2_intervals", config={"horizons": HORIZONS,
                       "returns": "adjacent_close_to_close_within_session", "pm_anchor": 121,
                       "floor": settings.log_floor}, inputs=source_files, rows=rows,
                       first_date=start.isoformat(), last_date=end.isoformat())
    return {"processed_days": processed, "interval_rows": rows}


def select_liquid100(daily: pl.DataFrame, calendar: pl.DataFrame, membership: pl.DataFrame,
                     *, lookback: int = 60, count: int = 100) -> pl.DataFrame:
    """Rank at first trading day using exactly the preceding calendar dates.

    Missing historical amounts invalidate the window; a stock's later entry
    into the index during the month does not retroactively make it eligible.
    """
    days = calendar.filter(pl.col("is_observed_market_day")).select("trade_date").sort("trade_date")
    grid = daily.select("ts_code").unique().join(days, how="cross")
    history = (grid.join(daily, on=["ts_code", "trade_date"], how="left", validate="1:1")
               .sort(["ts_code", "trade_date"])
               .with_columns(pl.col("amount_cny").shift(1).rolling_mean(lookback, min_samples=lookback)
                             .over("ts_code").alias("prior_60d_amount")))
    starts = (days.with_columns(pl.col("trade_date").dt.truncate("1mo").alias("month"))
              .group_by("month").agg(pl.col("trade_date").min().alias("selection_date")))
    eligible = (history.join(starts, left_on="trade_date", right_on="selection_date")
                .join(membership.select("ts_code", "effective_from", "effective_to").unique(), on="ts_code")
                .filter((pl.col("effective_from") <= pl.col("trade_date")) &
                        (pl.col("effective_to").is_null() | (pl.col("trade_date") < pl.col("effective_to"))))
                .filter(pl.col("prior_60d_amount").is_not_null())
                .select("month", "ts_code", "trade_date", "prior_60d_amount").unique()
                .sort(["month", "prior_60d_amount", "ts_code"], descending=[False, True, False])
                .with_columns(pl.col("ts_code").cum_count().over("month").alias("rank"))
                .filter(pl.col("rank") <= count).rename({"trade_date": "selection_date"}))
    return eligible


def build_liquid100(settings: Settings) -> dict[str, int]:
    """Construct a monthly, point-in-time liquid-100 pool from the dynamic union."""
    intervals = pl.scan_parquet(str(settings.research_v2 / "intervals" / "year=*" / "trade_date=*" / "intervals.parquet"))
    membership = pl.scan_parquet(settings.research_v2 / "reference" / "membership_intervals.parquet")
    daily = (intervals.filter(pl.col("horizon_minutes") == 10)
             .group_by(["trade_date", "ts_code"]).agg(pl.col("amount_cny").sum().alias("amount_cny")))
    months = select_liquid100(daily.collect(), pl.read_parquet(settings.research_v2 / "reference/trading_calendar.parquet"),
                             membership.collect())
    root = settings.research_v2 / "reference"
    atomic_parquet(months, root / "liquid100_monthly.parquet")
    return {"monthly_memberships": months.height, "months": months["month"].n_unique()}
