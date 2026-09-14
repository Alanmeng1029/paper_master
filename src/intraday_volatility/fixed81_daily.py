"""Canonical fixed81 daily realized-volatility observations.

This module deliberately aggregates the validated interval layer instead of
adding logged intraday observations.  It therefore provides one daily target
contract for both Daily2Daily and Intraday2Daily experiments.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from .author_protocol import author_transform
from .io import atomic_json, atomic_parquet


DAILY_COLUMNS = [
    "trade_date", "ts_code", "daily_rv", "daily_log_rv",
    "rv_zero_before_clip", "rv_positive", "rv_negative", "rq",
    "n_adjacent_returns", "structural_complete",
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def aggregate_daily_intervals(frame: pl.DataFrame, code: str) -> pl.DataFrame:
    """Aggregate one stock's 10-minute interval rows to a 239-return day."""
    required = {
        "trade_date", "horizon_minutes", "rv_1m", "rv_positive",
        "rv_negative", "sum_r4", "n_adjacent_returns", "structural_complete",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"interval frame missing columns: {sorted(missing)}")
    ten = frame.filter(pl.col("horizon_minutes") == 10)
    if ten.is_empty():
        raise ValueError(f"no 10-minute intervals for {code}")
    daily = (
        ten.group_by("trade_date")
        .agg(
            pl.col("rv_1m").sum().alias("daily_rv"),
            pl.col("rv_positive").sum().alias("rv_positive"),
            pl.col("rv_negative").sum().alias("rv_negative"),
            pl.col("sum_r4").sum().alias("sum_r4"),
            pl.col("n_adjacent_returns").sum().alias("n_adjacent_returns"),
        )
        .sort("trade_date")
        .with_columns(
            pl.lit(code).alias("ts_code"),
            (pl.col("n_adjacent_returns") == 239).alias("structural_complete"),
            (pl.col("sum_r4") * (239.0 / 3.0)).alias("rq"),
        )
    )
    if not daily["structural_complete"].all():
        raise ValueError(f"incomplete daily return grid for {code}")
    # The interval producer marks each 10-minute bin complete.  The structural
    # noon boundary is represented by the day-level count (239 rather than
    # 240), so it must not be inferred from an interval-level false flag.
    return daily.drop("sum_r4")


def align_daily_calendar(daily: pl.DataFrame, calendar: pl.DataFrame, code: str) -> pl.DataFrame:
    """Insert absent stock-days before the frozen author-style forward fill."""
    if calendar.columns != ["trade_date"] or calendar["trade_date"].n_unique() != calendar.height:
        raise ValueError("daily calendar must contain unique trade_date rows")
    extra = daily.select("trade_date").join(calendar, on="trade_date", how="anti")
    if not extra.is_empty():
        raise ValueError(f"daily observations contain dates outside the calendar for {code}")
    return (calendar.join(daily.drop("ts_code"), on="trade_date", how="left", validate="1:1")
            .with_columns(pl.lit(code).alias("ts_code"),
                          pl.col("structural_complete").fill_null(False),
                          pl.col("n_adjacent_returns").fill_null(0))
            .select("trade_date", "ts_code", "daily_rv", "rv_positive", "rv_negative", "rq",
                    "n_adjacent_returns", "structural_complete"))


def transform_daily_observations(
    daily: pl.DataFrame, epsilon: float, quantiles: list[float]
) -> tuple[pl.DataFrame, list[float] | None]:
    """Apply the frozen daily label policy: ffill, full-sample clip, then log."""
    if daily.is_empty() or not daily["structural_complete"].any():
        raise ValueError("daily observations must contain at least one structurally complete day")
    raw = daily["daily_rv"].to_numpy()
    filled, _ = author_transform(raw, clip=False, quantiles=quantiles)
    zero = filled == 0.0
    clipped, bounds = author_transform(raw, clip=True, quantiles=quantiles)
    if not np.isfinite(clipped).all() or (clipped < 0).any():
        raise ValueError("daily RV label transform produced invalid values")
    filled_components = {}
    for column in ("rv_positive", "rv_negative", "rq"):
        values, _ = author_transform(daily[column].to_numpy(), clip=False)
        if not np.isfinite(values).all():
            raise ValueError(f"daily {column} cannot be forward-filled on the complete calendar")
        filled_components[column] = pl.Series(column, values)
    transformed = daily.with_columns(
        pl.Series("daily_rv", clipped),
        pl.Series("daily_log_rv", np.log(clipped + epsilon)),
        pl.Series("rv_zero_before_clip", zero),
        *filled_components.values(),
    )
    return transformed.select(DAILY_COLUMNS), bounds


def build_fixed81_daily_observations(config_path: Path, output_root: Path | None = None) -> dict:
    """Build immutable daily labels and the inclusive fixed81 market series."""
    config = yaml.safe_load(config_path.read_text())
    project = config_path.resolve().parent.parent
    root = project / config["artifact_root"]
    members_path = root / "reference" / "fixed_universe" / "members.parquet"
    calendar_path = root / "reference" / "trading_calendar.parquet"
    members = pl.read_parquet(members_path).sort("ts_code")["ts_code"].to_list()
    if len(members) != int(config["fixed_universe"]["expected_member_count"]):
        raise ValueError("fixed81 inventory mismatch")
    destination = output_root or root / "observations_fixed81_daily"
    manifest_path = destination / "manifest.json"
    identity = {
        "asset": "author_v3_fixed81_daily_observations",
        "fixed_universe_id": config["fixed_universe"]["id"],
        "label": "daily_rv_from_239_within_session_adjacent_returns_ffill_clip_log",
        "market": "inclusive_equal_weight_fixed81_daily_log_rv",
        "zero_flag": "daily_ffill_rv_equals_zero_before_clip_v1",
        "quantiles": config["quantiles"],
        "epsilon": config["epsilon"],
    }
    if manifest_path.exists():
        prior = json.loads(manifest_path.read_text())
        if prior.get("identity") != identity:
            raise ValueError("daily observation identity changed; choose a new output root")
        return {"status": "already_complete", "root": str(destination), "stocks": len(members)}
    if destination.exists():
        raise ValueError(f"refusing incomplete daily output root: {destination}")
    calendar = (
        pl.read_parquet(calendar_path)
        .filter(pl.col("is_observed_market_day"))
        .select("trade_date")
        .sort("trade_date")
    )
    frames: list[pl.DataFrame] = []
    inputs = [config_path, members_path, calendar_path, Path(__file__)]
    for code in members:
        files = sorted((root / "intervals_by_stock" / f"ts_code={code}").glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"missing interval shards for {code}")
        raw = pl.read_parquet(files)
        daily = aggregate_daily_intervals(raw, code)
        daily = align_daily_calendar(daily, calendar, code)
        transformed, bounds = transform_daily_observations(
            daily, float(config["epsilon"]), config["quantiles"]
        )
        path = destination / f"stock={code}" / "observations.parquet"
        atomic_parquet(transformed, path)
        atomic_json({"clip_bounds": bounds, "n_adjacent_returns": 239}, path.with_suffix(".json"))
        frames.append(transformed.select("trade_date", "ts_code", "daily_log_rv"))
        inputs.extend(files)
    stacked = pl.concat(frames)
    market = (
        stacked.group_by("trade_date")
        .agg(pl.col("daily_log_rv").mean().alias("market_daily_log_rv"), pl.len().alias("market_n"))
        .sort("trade_date")
    )
    if market.height != calendar.height or market["market_n"].to_list() != [len(members)] * calendar.height:
        raise ValueError("daily market series is incomplete")
    atomic_parquet(market, destination / "market_observations.parquet")
    atomic_json({
        "identity": identity,
        "stocks": len(members),
        "rows_per_stock": calendar.height,
        "market_rows": market.height,
        "first_date": str(calendar["trade_date"][0]),
        "last_date": str(calendar["trade_date"][-1]),
        "input_hashes": {str(path): _sha256(path) for path in inputs},
    }, manifest_path)
    return {"status": "complete", "root": str(destination), "stocks": len(members), "rows_per_stock": calendar.height}
