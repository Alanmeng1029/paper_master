"""Point-in-time pool assignment and causal feature panels for research_v2."""
from __future__ import annotations

from pathlib import Path

import polars as pl

from .config import Settings
from .io import atomic_parquet, write_manifest

POOLS = ("csi300", "csi500", "union", "liquid100")


def _pool_rows(intervals: pl.DataFrame, membership: pl.DataFrame, pool: str) -> pl.DataFrame:
    if pool == "liquid100":
        raise ValueError("liquid100 needs monthly membership")
    codes = {"csi300": "000300.SH", "csi500": "000905.SH"}
    if pool == "union":
        # A stock may have overlapping 300/500 intervals.  An as-of join on
        # the combined table can select an expired interval even while the
        # other index remains active, so resolve each index independently.
        parts = [_pool_rows(intervals, membership, name) for name in ("csi300", "csi500")]
        return pl.concat(parts).unique(["trade_date", "ts_code", "session", "time_block", "horizon_minutes"])
    selected = membership.filter(pl.col("index_code") == codes[pool])
    left = intervals.sort(["ts_code", "trade_date"])
    right = selected.sort(["ts_code", "effective_from"])
    joined = left.join_asof(right, left_on="trade_date", right_on="effective_from", by="ts_code", strategy="backward")
    return joined.filter(pl.col("index_code").is_not_null() &
                         (pl.col("effective_to").is_null() | (pl.col("effective_to") > pl.col("trade_date"))))


def _calendar_daily_features(panel: pl.DataFrame, calendar: pl.DataFrame, floor: float) -> pl.DataFrame:
    """Daily HAR variables on a calendar grid so missing days never compress time."""
    daily = (panel.group_by(["ts_code", "trade_date"])
             .agg(pl.col("rv_1m").sum().alias("daily_rv"))
             .with_columns(pl.when(pl.col("daily_rv") > 0).then(pl.col("daily_rv").log())
                           .otherwise(pl.lit(floor).log()).alias("daily_log_rv")))
    codes = panel.select("ts_code").unique()
    grid = codes.join(calendar.select("trade_date", "calendar_index"), how="cross")
    return (grid.join(daily, on=["ts_code", "trade_date"], how="left")
        .sort(["ts_code", "calendar_index"])
        .with_columns(
            pl.col("daily_log_rv").shift(1).over("ts_code").alias("own_daily_lag_1"),
            pl.col("daily_log_rv").shift(1).rolling_mean(5, min_samples=5).over("ts_code").alias("own_daily_lag_5"),
            pl.col("daily_log_rv").shift(1).rolling_mean(21, min_samples=21).over("ts_code").alias("own_daily_lag_21"),
        ))


def _add_exact_slot_lags(frame: pl.DataFrame, source: pl.DataFrame, *, max_lag: int = 21) -> pl.DataFrame:
    """Join lagged fixed-slot values by calendar index, preserving missing days."""
    keys = ["ts_code", "session", "time_block"]
    result = frame
    source = source.select(*keys, "calendar_index", pl.col("log_rv").alias("_lag_value"))
    for lag in range(1, max_lag + 1):
        right = source.with_columns((pl.col("calendar_index") + lag).alias("calendar_index")).rename(
            {"_lag_value": f"own_slot_lag_{lag}"})
        result = result.join(right, on=[*keys, "calendar_index"], how="left")
    return result


def _add_target_slot_lags(frame: pl.DataFrame, source: pl.DataFrame, *, max_lag: int = 21) -> pl.DataFrame:
    """Attach history for the *forecast* slot, not the current input slot."""
    result = frame
    slot_source = source.select("ts_code", "session", "time_block", "calendar_index",
                                pl.col("log_rv").alias("_target_slot_value"))
    for lag in range(1, max_lag + 1):
        right = (slot_source.with_columns((pl.col("calendar_index") + lag).alias("calendar_index"))
                 .rename({"time_block": "target_block", "_target_slot_value": f"target_slot_lag_{lag}"}))
        result = result.join(right, on=["ts_code", "session", "target_block", "calendar_index"], how="left")
    return result


def _expected_member_counts(calendar: pl.DataFrame, membership: pl.DataFrame, pool: str,
                            liquid100: pl.DataFrame | None = None) -> pl.DataFrame:
    if pool == "liquid100":
        assert liquid100 is not None
        return (calendar.with_columns(pl.col("trade_date").dt.truncate("1mo").alias("month"))
                .join(liquid100.group_by("month").agg(pl.col("ts_code").n_unique().alias("expected_member_n")),
                      on="month", how="left").select("trade_date", "expected_member_n"))
    codes = {"csi300": "000300.SH", "csi500": "000905.SH"}
    selected = membership if pool == "union" else membership.filter(pl.col("index_code") == codes[pool])
    return (calendar.select("trade_date").join(selected, how="cross")
            .filter((pl.col("effective_from") <= pl.col("trade_date"))
                    & (pl.col("effective_to").is_null() | (pl.col("effective_to") > pl.col("trade_date"))))
            .group_by("trade_date").agg(pl.col("ts_code").n_unique().alias("expected_member_n")))


def build_features_v2(settings: Settings, pool: str, horizon: int) -> dict[str, int]:
    if pool not in POOLS:
        raise ValueError(f"unknown pool {pool}; choose one of {POOLS}")
    root = settings.research_v2
    interval_files = sorted((root / "intervals").glob("year=*/trade_date=*/intervals.parquet"))
    if not interval_files:
        raise FileNotFoundError("research_v2 intervals missing; run `research-v2-intervals` first")
    panel = pl.read_parquet(interval_files).filter(pl.col("horizon_minutes") == horizon)
    calendar = (pl.read_parquet(root / "reference" / "trading_calendar.parquet")
                .filter(pl.col("is_observed_market_day")).sort("trade_date")
                .with_row_index("calendar_index"))
    liquid100 = None
    if pool == "liquid100":
        monthly = pl.read_parquet(root / "reference" / "liquid100_monthly.parquet")
        liquid100 = monthly
        panel = panel.with_columns(pl.col("trade_date").dt.truncate("1mo").alias("month")).join(
            monthly.select("month", "ts_code"), on=["month", "ts_code"], how="inner").drop("month")
    else:
        membership = pl.read_parquet(root / "reference" / "membership_intervals.parquet")
        panel = _pool_rows(panel, membership, pool)
    panel = panel.join(calendar, on="trade_date", how="inner")
    # Market and daily variables must be formed from observations available at
    # the origin.  Do this before the future-label eligibility filter.
    observed = panel
    market = (observed.filter(pl.col("is_complete")).group_by(["trade_date", "session", "time_block"])
              .agg(pl.len().alias("market_n"), pl.col("log_rv").sum().alias("market_log_sum")))
    expected = _expected_member_counts(calendar, pl.read_parquet(root / "reference" / "membership_intervals.parquet"),
                                       pool, liquid100)
    daily = _calendar_daily_features(observed.filter(pl.col("is_complete")), calendar, settings.log_floor)
    # Target labels must be complete; the current block may be structurally
    # incomplete (the first afternoon block), as prescribed by the protocol.
    panel = panel.sort(["ts_code", "trade_date", "session", "time_block"])
    panel = panel.with_columns(
        pl.col("log_rv").shift(-1).over(["ts_code", "trade_date", "session"]).alias("target_log_rv"),
        pl.col("is_complete").shift(-1).over(["ts_code", "trade_date", "session"]).alias("target_is_complete"),
        pl.col("time_block").shift(-1).over(["ts_code", "trade_date", "session"]).alias("target_block"),
    ).filter((pl.col("target_block") == pl.col("time_block") + 1) & pl.col("target_is_complete"))
    panel = panel.join(market, on=["trade_date", "session", "time_block"], how="left").join(
        expected, on="trade_date", how="left").with_columns(
        pl.when(pl.col("is_complete") & (pl.col("market_n") > 1))
        .then((pl.col("market_log_sum") - pl.col("log_rv")) / (pl.col("market_n") - 1))
        .otherwise(None).alias("market_loo_current"),
        (pl.col("market_n") / pl.col("expected_member_n")).alias("market_coverage"),
    )
    panel = panel.join(daily.select("ts_code", "trade_date", "own_daily_lag_1", "own_daily_lag_5", "own_daily_lag_21"),
                       on=["ts_code", "trade_date"], how="left")
    panel = _add_exact_slot_lags(panel, observed)
    panel = _add_target_slot_lags(panel, observed)
    target_slot_lags = [pl.col(f"target_slot_lag_{lag}") for lag in range(1, 22)]
    panel = panel.with_columns(
        pl.when(pl.all_horizontal([value.is_not_null() for value in target_slot_lags]))
        .then(pl.mean_horizontal(target_slot_lags)).otherwise(None).alias("target_slot_seasonality_21"),
        pl.col("own_slot_lag_1").alias("own_current_slot_lag_1"),
    ).with_columns(
        pl.lit(pool).alias("pool"), pl.lit(horizon).cast(pl.Int16).alias("horizon_minutes"),
        pl.lit(settings.random_seed).cast(pl.Int32).alias("random_seed"),
        pl.col("origin_minute_index").alias("available_at_minute_index"),
    )
    destination = root / "features" / f"pool={pool}" / f"horizon={horizon}" / "features.parquet"
    atomic_parquet(panel, destination)
    write_manifest(destination.parent, asset="research_v2_features", config={
        "pool": pool, "horizon": horizon, "slot_lags": 21, "market": "current_leave_one_out",
        "calendar_lags": "exact_observed_calendar_days", "seed": settings.random_seed,
    }, inputs=interval_files, rows=panel.height,
       first_date=str(panel["trade_date"].min()), last_date=str(panel["trade_date"].max()),
       extra={"symbols": panel["ts_code"].n_unique()})
    return {"rows": panel.height, "symbols": panel["ts_code"].n_unique()}
