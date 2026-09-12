from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
import math

import polars as pl

from .config import Settings
from .io import atomic_parquet, parquet_files, write_manifest


BAR_COLUMNS = ["ts_code", "datetime", "minute_index", "open", "high", "low", "close", "volume_share", "amount_cny"]


def _day_files(settings: Settings, day: date) -> list[Path]:
    return parquet_files(settings.source_root / "canonical" / "minute",
                         f"year={day:%Y}/month={day:%m}/trade_date={day.isoformat()}/*.parquet")


def _member_symbols(settings: Settings, day: date) -> set[str]:
    membership = pl.read_parquet(settings.reference / "legacy_index_membership.parquet")
    # Existing membership is retained for engineering validation only.  Its manifest
    # explicitly marks it unverified and prevents claiming formal OOS results.
    return set(membership.filter(
        (pl.col("effective_from") <= pl.lit(day)) &
        (pl.col("effective_to").is_null() | (pl.col("effective_to") > pl.lit(day)))
    )["ts_code"].to_list())


def _returns(frame: pl.DataFrame) -> pl.DataFrame:
    """Compute only adjacent close-to-close returns inside AM/PM sessions.

    The 09:30 auction return and the 13:01 first afternoon bar are deliberately
    excluded pending supplier confirmation.  Thus no lunch or overnight price
    change can become a one-minute return.
    """
    return (frame.sort(["ts_code", "minute_index"])
        .with_columns(
            pl.when(pl.col("minute_index") <= 120).then(pl.lit("AM")).otherwise(pl.lit("PM")).alias("session"),
        )
        .with_columns(
            pl.col("close").shift(1).over(["ts_code", "session"]).alias("previous_close"),
            pl.col("minute_index").shift(1).over(["ts_code", "session"]).alias("previous_index"),
        )
        .with_columns(
            pl.when((pl.col("minute_index") - pl.col("previous_index") == 1) &
                    (pl.col("minute_index") != 0) & (pl.col("minute_index") != 121))
            .then((pl.col("close") / pl.col("previous_close")).log()).otherwise(None).alias("log_return")
        ))


def _base(frame: pl.DataFrame, day: date, universe_count: int) -> pl.DataFrame:
    returns = _returns(frame).filter(pl.col("log_return").is_not_null())
    # `return_block_5m` is anchored within each session and contains exactly five
    # one-minute returns only when quality is complete.
    returns = returns.with_columns(
        pl.when(pl.col("session") == "AM").then((pl.col("minute_index") - 1) // 5)
        .otherwise((pl.col("minute_index") - 122) // 5).cast(pl.Int16).alias("return_block_5m")
    )
    return (returns.group_by(["ts_code", "session", "return_block_5m"])
        .agg(
            pl.len().alias("n_adjacent_one_minute_returns"),
            pl.col("log_return").pow(2).sum().alias("rv_1m_sum"),
            (pl.col("log_return").sum().pow(2)).alias("rv_5m_return_sq"),
            pl.col("volume_share").sum().alias("volume_share"),
            pl.col("amount_cny").sum().alias("amount_cny"),
            pl.col("minute_index").min().alias("first_minute_index"),
            pl.col("minute_index").max().alias("last_minute_index"),
        )
        .with_columns(
            pl.lit(day).cast(pl.Date).alias("trade_date"),
            (pl.col("n_adjacent_one_minute_returns") == 5).alias("is_complete_5m"),
            pl.lit(universe_count).cast(pl.Int32).alias("universe_member_count"),
            pl.lit("unverified_legacy_membership").alias("universe_status"),
        )
        .select(["trade_date", "ts_code", "session", "return_block_5m", "first_minute_index", "last_minute_index",
                 "n_adjacent_one_minute_returns", "rv_1m_sum", "rv_5m_return_sq", "volume_share", "amount_cny",
                 "is_complete_5m", "universe_member_count", "universe_status"])
        .sort(["ts_code", "session", "return_block_5m"]))


def _panel(base: pl.DataFrame, day: date, floor: float) -> pl.DataFrame:
    """Build session-contained 30-minute RV from six five-minute base blocks."""
    base = base.with_columns((pl.col("return_block_5m") // 6).alias("time_block"))
    panel = (base.group_by(["ts_code", "session", "time_block"])
        .agg(
            pl.col("n_adjacent_one_minute_returns").sum().alias("n_one_minute_returns"),
            pl.col("rv_1m_sum").sum().alias("rv_1m"),
            pl.col("rv_5m_return_sq").sum().alias("rv_5m"),
            pl.col("first_minute_index").min().alias("first_minute_index"),
            pl.col("last_minute_index").max().alias("last_minute_index"),
            pl.col("universe_member_count").first(), pl.col("universe_status").first(),
        )
        .with_columns(
            pl.lit(day).cast(pl.Date).alias("trade_date"),
            (pl.col("n_one_minute_returns") == 30).alias("is_complete_30m"),
            pl.when(pl.col("rv_1m") > 0).then(pl.col("rv_1m").log()).otherwise(pl.lit(None, dtype=pl.Float64)).alias("log_rv_1m_raw"),
            pl.when(pl.col("rv_1m") > 0).then(pl.col("rv_1m").log()).otherwise(pl.lit(floor).log()).alias("log_rv_1m_floor"),
            pl.when(pl.col("rv_5m") > 0).then(pl.col("rv_5m").log()).otherwise(pl.lit(None, dtype=pl.Float64)).alias("log_rv_5m_raw"),
            pl.when(pl.col("rv_5m") > 0).then(pl.col("rv_5m").log()).otherwise(pl.lit(floor).log()).alias("log_rv_5m_floor"),
        )
        .select(["trade_date", "ts_code", "session", "time_block", "first_minute_index", "last_minute_index",
                 "n_one_minute_returns", "rv_1m", "rv_5m", "log_rv_1m_raw", "log_rv_1m_floor", "log_rv_5m_raw", "log_rv_5m_floor",
                 "is_complete_30m", "universe_member_count", "universe_status"])
        .sort(["ts_code", "session", "time_block"]))
    return panel


def build_rv(settings: Settings, start: date, end: date, *, replace: bool = False) -> dict[str, int]:
    calendar = pl.read_parquet(settings.reference / "trading_calendar.parquet").filter(
        (pl.col("trade_date") >= pl.lit(start)) & (pl.col("trade_date") <= pl.lit(end)) & pl.col("is_observed_market_day")
    )
    processed = skipped = base_rows = panel_rows = 0
    all_inputs: list[Path] = []
    for day in calendar["trade_date"].to_list():
        base_file = settings.rv_base / f"year={day:%Y}" / f"trade_date={day.isoformat()}" / "base.parquet"
        panel_file = settings.rv_panel / f"year={day:%Y}" / f"trade_date={day.isoformat()}" / "panel.parquet"
        if panel_file.exists() and not replace:
            skipped += 1
            continue
        files = _day_files(settings, day)
        if not files:
            continue
        members = _member_symbols(settings, day)
        if not members:
            continue
        frame = pl.read_parquet(files, columns=BAR_COLUMNS).filter(pl.col("ts_code").is_in(members))
        raw_base = _base(frame, day, len(members))
        raw_panel = _panel(raw_base, day, settings.log_floor)
        atomic_parquet(raw_base, base_file)
        atomic_parquet(raw_panel, panel_file)
        quality = pl.DataFrame({
            "trade_date": [day], "universe_member_count": [len(members)],
            "observed_member_count": [frame["ts_code"].n_unique()],
            "missing_member_count": [len(members) - frame["ts_code"].n_unique()],
            "raw_bar_rows": [frame.height],
            "duplicate_key_rows": [frame.height - frame.select("ts_code", "datetime").unique().height],
            "zero_volume_bar_rows": [frame.filter(pl.col("volume_share") == 0).height],
            "complete_30m_rows": [raw_panel.filter(pl.col("is_complete_30m")).height],
            "incomplete_30m_rows": [raw_panel.filter(~pl.col("is_complete_30m")).height],
            "universe_status": [settings.universe_status],
        })
        atomic_parquet(quality, settings.quality / "daily" / f"trade_date={day.isoformat()}" / "quality.parquet")
        all_inputs.extend(files)
        processed += 1; base_rows += raw_base.height; panel_rows += raw_panel.height
    if processed:
        write_manifest(settings.rv_base, asset="rv_base_5m_v1", config={"returns": "adjacent_close_to_close_within_session", "opening": "excluded", "afternoon_first_bar": "excluded"},
                       inputs=all_inputs, rows=base_rows, first_date=start.isoformat(), last_date=end.isoformat())
        write_manifest(settings.rv_panel, asset="rv_panel_v1", config={"horizon_minutes": 30, "sampling": [1, 5], "floor": settings.log_floor},
                       inputs=all_inputs, rows=panel_rows, first_date=start.isoformat(), last_date=end.isoformat())
    return {"processed_days": processed, "skipped_days": skipped, "base_rows": base_rows, "panel_rows": panel_rows}
