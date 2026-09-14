"""Independently validate materialized fixed81 next-day input rows."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from intraday_volatility.io import atomic_json


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("artifacts/research_v3_author"))
    parser.add_argument("--task", choices=["daily2daily", "intraday10m2daily", "intraday30m2daily", "intraday60m2daily"], required=True)
    args = parser.parse_args()
    run = args.root / "nextday_fixed81" / f"task={args.task}"
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("identity", {}).get("target") != "next_complete_daily_log_rv":
        raise ValueError("wrong next-day target identity")
    daily_root = args.root / "observations_fixed81_daily"
    daily_validation = json.loads((daily_root / "validation.json").read_text())
    if daily_validation.get("status") != "passed":
        raise ValueError("daily observations are not independently validated")
    members = pl.read_parquet(args.root / "reference/fixed_universe/members.parquet").sort("ts_code")["ts_code"].to_list()
    market_daily = pl.read_parquet(daily_root / "market_observations.parquet").sort("trade_date")
    market_values = market_daily["market_daily_log_rv"].to_numpy()
    dates = market_daily["trade_date"].to_numpy()
    origins = np.arange(19, len(dates) - 1)
    horizon = None if args.task == "daily2daily" else int(args.task.removeprefix("intraday").removesuffix("m2daily"))
    if horizon is not None:
        bins = 240 // horizon
        market_intraday_frame = pl.read_parquet(
            args.root / "observations_fixed81_zero_flags" / f"horizon={horizon}" / "market_observations.parquet").sort(["trade_date", "slot"])
        market_intraday = market_intraday_frame["market_log_rv"].to_numpy().reshape(len(dates), bins)
    else:
        bins = 0
        market_intraday = None
    hashes = {}
    for code in members:
        daily_path = daily_root / f"stock={code}" / "observations.parquet"
        daily = pl.read_parquet(daily_path).sort("trade_date")
        own = daily["daily_log_rv"].to_numpy()
        zero = daily["rv_zero_before_clip"].to_numpy()
        rows_path = run / f"stock={code}" / "rows.parquet"
        rows = pl.read_parquet(rows_path).sort("trade_date")
        if rows.height != len(origins) or rows["ts_code"].unique().to_list() != [code]:
            raise ValueError(f"next-day row inventory mismatch for {code}")
        if not np.array_equal(rows["trade_date"].to_numpy(), dates[origins]):
            raise ValueError(f"origin dates differ for {code}")
        if not np.array_equal(rows["target_trade_date"].to_numpy(), dates[origins + 1]):
            raise ValueError(f"target dates differ for {code}")
        np.testing.assert_array_equal(rows["target_daily_log_rv"], own[origins + 1])
        np.testing.assert_array_equal(rows["sample_eligible"], ~(zero[origins] | zero[origins + 1]))
        if horizon is None:
            for column in range(20):
                np.testing.assert_array_equal(rows[f"own_d2d_{column:02d}"], own[column:column + len(origins)])
                np.testing.assert_array_equal(rows[f"market_d2d_{column:02d}"], market_values[column:column + len(origins)])
        else:
            intraday = pl.read_parquet(
                args.root / "observations_fixed81_zero_flags" / f"horizon={horizon}" / f"stock={code}" / "observations.parquet").sort(["trade_date", "slot"])
            own_intraday = intraday["log_rv"].to_numpy().reshape(len(dates), bins)
            for column in range(19):
                np.testing.assert_array_equal(rows[f"own_i2d_{column:02d}"], own[column:column + len(origins)])
                np.testing.assert_array_equal(rows[f"market_i2d_{column:02d}"], market_values[column:column + len(origins)])
            for slot in range(bins):
                np.testing.assert_array_equal(rows[f"own_i2d_{19 + slot:02d}"], own_intraday[origins, slot])
                np.testing.assert_array_equal(rows[f"market_i2d_{19 + slot:02d}"], market_intraday[origins, slot])
        hashes[str(rows_path)] = sha256(rows_path)
    result = {"status": "passed", "task": args.task, "stocks": len(members), "rows_per_stock": len(origins),
              "target": "next_complete_daily_log_rv", "daily_zero_eligibility": "origin_and_target_only",
              "sequence": "oldest_to_newest; current daily replaced by ordered intraday slots for Intraday2Daily",
              "manifest_hash": sha256(manifest_path), "output_hashes": hashes,
              "validator_hash": sha256(Path(__file__))}
    atomic_json(result, run / "validation.json")
    print(json.dumps({key: value for key, value in result.items() if key != "output_hashes"}))


if __name__ == "__main__":
    main()
