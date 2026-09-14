"""Independently validate canonical fixed81 daily observations."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from intraday_volatility.io import atomic_json


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def independent_forward_fill(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=float).copy()
    previous = np.nan
    for index, value in enumerate(result):
        if np.isfinite(value):
            previous = value
        elif np.isfinite(previous):
            result[index] = previous
    if not np.isfinite(result).all():
        raise ValueError("daily series has a leading or unfillable missing value")
    return result


def raw_daily(files: list[Path], horizon: int) -> pl.DataFrame:
    frame = pl.read_parquet(files, columns=["trade_date", "horizon_minutes", "rv_1m", "rv_positive",
                                                   "rv_negative", "sum_r4", "n_adjacent_returns"])
    return (frame.filter(pl.col("horizon_minutes") == horizon).group_by("trade_date")
            .agg(pl.col("rv_1m").sum().alias("daily_rv_raw"),
                 pl.col("rv_positive").sum().alias("rv_positive_raw"),
                 pl.col("rv_negative").sum().alias("rv_negative_raw"),
                 (pl.col("sum_r4").sum() * (239.0 / 3.0)).alias("rq_raw"),
                 pl.col("n_adjacent_returns").sum().alias("n_adjacent_returns_raw"))
            .sort("trade_date"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/author_v3.yaml"))
    parser.add_argument("--run", type=Path,
                        default=Path("artifacts/research_v3_author/observations_fixed81_daily"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    project = args.config.resolve().parent.parent
    root = project / config["artifact_root"]
    members = pl.read_parquet(root / "reference/fixed_universe/members.parquet").sort("ts_code")["ts_code"].to_list()
    calendar = (pl.read_parquet(root / "reference/trading_calendar.parquet")
                .filter(pl.col("is_observed_market_day")).select("trade_date").sort("trade_date"))
    if len(members) != 81 or calendar.height == 0:
        raise ValueError("fixed81 reference contract failed")
    manifest_path = args.run / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("stocks") != 81 or manifest.get("rows_per_stock") != calendar.height:
        raise ValueError("daily manifest inventory differs from reference")

    market_columns = []
    missing_stock_days = 0
    max_cross_frequency_difference = 0.0
    max_output_difference = 0.0
    output_hashes = {}
    for code in members:
        files = sorted((root / "intervals_by_stock" / f"ts_code={code}").glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"missing interval shards for {code}")
        by_horizon = {horizon: raw_daily(files, horizon) for horizon in (10, 30, 60)}
        for horizon, raw in by_horizon.items():
            if not raw["n_adjacent_returns_raw"].eq(239).all():
                raise ValueError(f"{code} horizon={horizon} contains a day without 239 adjacent returns")
        reference = by_horizon[10].select("trade_date", "daily_rv_raw")
        for horizon in (30, 60):
            joined = reference.join(by_horizon[horizon].select("trade_date", "daily_rv_raw").rename(
                {"daily_rv_raw": "other"}), on="trade_date", how="inner", validate="1:1")
            if joined.height != reference.height or joined.height != by_horizon[horizon].height:
                raise ValueError(f"{code} cross-frequency daily dates differ at horizon={horizon}")
            difference = float(np.max(np.abs(joined["daily_rv_raw"].to_numpy() - joined["other"].to_numpy())))
            max_cross_frequency_difference = max(max_cross_frequency_difference, difference)
            np.testing.assert_allclose(joined["daily_rv_raw"], joined["other"], rtol=1e-12, atol=1e-18)

        aligned = calendar.join(by_horizon[10], on="trade_date", how="left", validate="1:1")
        observed = aligned["daily_rv_raw"].is_not_null().to_numpy()
        missing_stock_days += int((~observed).sum())
        raw_rv = independent_forward_fill(aligned["daily_rv_raw"].to_numpy())
        low, high = np.quantile(raw_rv, config["quantiles"])
        expected_rv = np.clip(raw_rv, low, high)
        expected_log = np.log(expected_rv + float(config["epsilon"]))
        expected_positive = independent_forward_fill(aligned["rv_positive_raw"].to_numpy())
        expected_negative = independent_forward_fill(aligned["rv_negative_raw"].to_numpy())
        expected_rq = independent_forward_fill(aligned["rq_raw"].to_numpy())
        expected_count = np.where(observed, 239, 0)

        output_path = args.run / f"stock={code}" / "observations.parquet"
        output = pl.read_parquet(output_path).sort("trade_date")
        if output.height != calendar.height or not output.select("trade_date").equals(calendar):
            raise ValueError(f"daily output calendar mismatch for {code}")
        comparisons = {
            "daily_rv": expected_rv, "daily_log_rv": expected_log,
            "rv_positive": expected_positive, "rv_negative": expected_negative, "rq": expected_rq,
            "n_adjacent_returns": expected_count,
        }
        for column, expected in comparisons.items():
            actual = output[column].to_numpy()
            difference = float(np.max(np.abs(actual.astype(float) - np.asarray(expected, dtype=float))))
            max_output_difference = max(max_output_difference, difference)
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-18)
        if not np.array_equal(output["structural_complete"].to_numpy(), observed):
            raise ValueError(f"structural completeness flags differ for {code}")
        if not np.array_equal(output["rv_zero_before_clip"].to_numpy(), raw_rv == 0.0):
            raise ValueError(f"zero-before-clip flags differ for {code}")
        market_columns.append(expected_log)
        output_hashes[str(output_path)] = sha256(output_path)

    expected_market = np.column_stack(market_columns).mean(axis=1)
    actual_market = pl.read_parquet(args.run / "market_observations.parquet").sort("trade_date")
    if actual_market.height != calendar.height or not actual_market.select("trade_date").equals(calendar):
        raise ValueError("daily market calendar mismatch")
    np.testing.assert_allclose(actual_market["market_daily_log_rv"], expected_market, rtol=1e-12, atol=1e-18)
    result = {
        "status": "passed", "stocks": len(members), "rows_per_stock": calendar.height,
        "missing_stock_days_forward_filled": missing_stock_days,
        "daily_return_count": 239, "cross_frequency_horizons": [10, 30, 60],
        "max_cross_frequency_daily_rv_difference": max_cross_frequency_difference,
        "max_output_difference": max_output_difference,
        "manifest_hash": sha256(manifest_path), "output_hashes": output_hashes,
        "validator_hash": sha256(Path(__file__)),
    }
    atomic_json(result, args.run / "validation.json")
    print(json.dumps({key: value for key, value in result.items() if key != "output_hashes"}))


if __name__ == "__main__":
    main()
