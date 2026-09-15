"""Independently reconstruct and validate SHAR/HARQ next-day feature inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from intraday_volatility.fixed81_nextday_robust import align_intraday_components, robust_feature_frame
from intraday_volatility.io import atomic_json


parser = argparse.ArgumentParser()
parser.add_argument("--config", type=Path, default=Path("configs/author_v3.yaml"))
parser.add_argument("--task", choices=["daily2daily", "intraday10m2daily", "intraday30m2daily", "intraday60m2daily"], required=True)
args = parser.parse_args()
config = yaml.safe_load(args.config.read_text())
project = args.config.resolve().parent.parent
root = project / config["artifact_root"]
run = root / "nextday_robust_fixed81" / f"task={args.task}"
manifest = json.loads((run / "manifest.json").read_text())
base_root = root / "nextday_fixed81" / f"task={args.task}"
daily_root = root / "observations_fixed81_daily"
members = pl.read_parquet(root / "reference/fixed_universe/members.parquet").sort("ts_code")["ts_code"].to_list()
horizon = None if args.task == "daily2daily" else int(args.task.removeprefix("intraday").removesuffix("m2daily"))
epsilon, quantiles = float(config["epsilon"]), [float(value) for value in config["quantiles"]]
max_difference = 0.0
hashes = {}
for code in members:
    base = pl.read_parquet(base_root / f"stock={code}" / "rows.parquet").sort("trade_date")
    daily = pl.read_parquet(daily_root / f"stock={code}" / "observations.parquet").sort("trade_date")
    components = None
    if horizon is not None:
        observation_path = root / "observations_fixed81_zero_flags" / f"horizon={horizon}" / f"stock={code}" / "observations.parquet"
        raw_paths = sorted((root / "intervals_by_stock" / f"ts_code={code}").glob("*.parquet"))
        components = align_intraday_components(pl.read_parquet(observation_path), pl.read_parquet(raw_paths),
                                                horizon=horizon, epsilon=epsilon, quantiles=quantiles)
    expected_shar, shar_names = robust_feature_frame(base, daily, model="shar", scheme="augmented",
                                                     epsilon=epsilon, quantiles=quantiles,
                                                     intraday_components=components)
    expected_harq, harq_names = robust_feature_frame(base, daily, model="harq", scheme="augmented",
                                                     epsilon=epsilon, quantiles=quantiles,
                                                     intraday_components=components)
    actual_path = run / f"stock={code}" / "rows.parquet"
    actual = pl.read_parquet(actual_path).sort("trade_date")
    metadata = ["trade_date", "target_trade_date", "ts_code", "target_daily_log_rv", "sample_eligible"]
    if not actual.select(metadata).equals(base.select(metadata)):
        raise ValueError(f"canonical target keys or eligibility differ for {code}")
    expected_columns = manifest["feature_schema"]["shar"] + manifest["feature_schema"]["harq"] + manifest["feature_schema"]["market"]
    expected = expected_shar.select(manifest["feature_schema"]["shar"] + manifest["feature_schema"]["market"]).hstack(
        expected_harq.select(manifest["feature_schema"]["harq"])).select(expected_columns)
    if expected_columns != [column for column in actual.columns if column not in metadata]:
        raise ValueError(f"feature order differs for {code}")
    difference = float(np.max(np.abs(expected.select(expected_columns).to_numpy() - actual.select(expected_columns).to_numpy())))
    max_difference = max(max_difference, difference)
    if difference != 0.0:
        raise ValueError(f"robust feature reconstruction differs for {code}: {difference}")
    hashes[str(actual_path)] = hashlib.sha256(actual_path.read_bytes()).hexdigest()
result = {"status": "passed", "task": args.task, "stocks": len(members),
          "rows_per_stock": pl.read_parquet(run / f"stock={members[0]}" / "rows.parquet").height,
          "target_keys_equal_canonical": True, "daily_zero_mask_equal_canonical": True,
          "semi_rv_and_rq_reconstructed": True, "max_feature_difference": max_difference,
          "output_hashes": hashes, "validator_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
atomic_json(result, run / "validation.json")
print(json.dumps({key: value for key, value in result.items() if key != "output_hashes"}))
