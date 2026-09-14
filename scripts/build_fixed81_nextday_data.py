"""Materialize fixed81 Daily2Daily or Intraday2Daily rows without training.

The output is deliberately model-neutral: each stock has the same next-day
daily target and eligibility mask, then individual model runners select their
allowed own/market predictor columns.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import polars as pl
import yaml

from intraday_volatility.fixed81_nextday import build_nextday_rows
from intraday_volatility.io import atomic_json, atomic_parquet


parser = argparse.ArgumentParser()
parser.add_argument("--config", type=Path, default=Path("configs/author_v3.yaml"))
parser.add_argument("--horizon", choices=["daily", "10", "30", "60"], required=True)
parser.add_argument("--output-root", type=Path)
args = parser.parse_args()

config = yaml.safe_load(args.config.read_text())
project = args.config.resolve().parent.parent
root = project / config["artifact_root"]
daily_root = root / "observations_fixed81_daily"
members_path = root / "reference" / "fixed_universe" / "members.parquet"
daily_manifest = daily_root / "manifest.json"
daily_validation = daily_root / "validation.json"
if not daily_manifest.is_file() or not daily_validation.is_file():
    raise SystemExit("build and validate canonical daily observations before next-day inputs")
if json.loads(daily_validation.read_text()).get("status") != "passed":
    raise SystemExit("canonical daily observation validation did not pass")
members = pl.read_parquet(members_path).sort("ts_code")["ts_code"].to_list()
if len(members) != int(config["fixed_universe"]["expected_member_count"]):
    raise SystemExit("fixed81 inventory mismatch")

horizon = None if args.horizon == "daily" else int(args.horizon)
kind = "daily2daily" if horizon is None else f"intraday{horizon}m2daily"
destination = args.output_root or root / "nextday_fixed81" / f"task={kind}"
manifest_path = destination / "manifest.json"
identity = {
    "asset": "author_v3_fixed81_nextday_inputs",
    "task": kind,
    "target": "next_complete_daily_log_rv",
    "daily_lags": 20,
    "intraday_current_day_replaces_daily_lag_0": horizon is not None,
    "daily_zero_eligibility": "origin_and_target_only",
    "fixed_universe_id": config["fixed_universe"]["id"],
}
if manifest_path.exists():
    prior = json.loads(manifest_path.read_text())
    if prior.get("identity") != identity:
        raise SystemExit("next-day input identity changed; choose a new output root")
    print(json.dumps({"status": "already_complete", "root": str(destination)}))
    raise SystemExit(0)
if destination.exists():
    raise SystemExit(f"refusing incomplete next-day output root: {destination}")

market_daily = pl.read_parquet(daily_root / "market_observations.parquet")
input_paths = [args.config, members_path, daily_manifest, daily_validation,
               daily_root / "market_observations.parquet", Path(__file__)]
if horizon is not None:
    intraday_root = root / "observations_fixed81_zero_flags" / f"horizon={horizon}"
    intraday_manifest = intraday_root / "manifest.json"
    market_intraday_path = intraday_root / "market_observations.parquet"
    if not intraday_manifest.is_file() or not market_intraday_path.is_file():
        raise SystemExit(f"missing canonical {horizon}-minute observations")
    market_intraday = pl.read_parquet(market_intraday_path)
    input_paths.extend([intraday_manifest, market_intraday_path])
else:
    intraday_root = None
    market_intraday = None

grid_reference: pl.DataFrame | None = None
audit = []
for code in members:
    daily_path = daily_root / f"stock={code}" / "observations.parquet"
    daily = pl.read_parquet(daily_path)
    input_paths.append(daily_path)
    if horizon is None:
        rows = build_nextday_rows(daily, market_daily)
    else:
        intraday_path = intraday_root / f"stock={code}" / "observations.parquet"
        input_paths.append(intraday_path)
        rows = build_nextday_rows(
            daily,
            market_daily,
            intraday=pl.read_parquet(intraday_path),
            market_intraday=market_intraday,
            horizon=horizon,
        )
    grid = rows.select("trade_date", "target_trade_date")
    if grid_reference is None:
        grid_reference = grid
    elif not grid.equals(grid_reference):
        raise RuntimeError(f"next-day origin grid differs across fixed81 stocks: {code}")
    if rows["ts_code"].unique().to_list() != [code] or not rows["target_daily_log_rv"].is_finite().all():
        raise RuntimeError(f"invalid next-day rows for {code}")
    atomic_parquet(rows, destination / f"stock={code}" / "rows.parquet")
    audit.append({"ts_code": code, "rows": rows.height, "eligible": int(rows["sample_eligible"].sum())})

if grid_reference is None:
    raise RuntimeError("empty fixed81 next-day inventory")
atomic_json({"identity": identity, "stocks": len(members), "rows_per_stock": grid_reference.height,
             "first_origin": str(grid_reference["trade_date"][0]),
             "last_target": str(grid_reference["target_trade_date"][-1]),
             "input_hashes": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in input_paths}}, manifest_path)
atomic_json({"per_stock": audit}, destination / "inventory_audit.json")
print(json.dumps({"status": "complete", "task": kind, "root": str(destination), "rows_per_stock": grid_reference.height}))
