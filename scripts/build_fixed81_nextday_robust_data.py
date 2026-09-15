"""Materialize audited SHAR/HARQ predictors on canonical next-day rows."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import polars as pl
import yaml

from intraday_volatility.fixed81_nextday_robust import align_intraday_components, robust_feature_frame
from intraday_volatility.io import atomic_json, atomic_parquet


parser = argparse.ArgumentParser()
parser.add_argument("--config", type=Path, default=Path("configs/author_v3.yaml"))
parser.add_argument("--task", choices=["daily2daily", "intraday10m2daily", "intraday30m2daily", "intraday60m2daily"], required=True)
parser.add_argument("--output-root", type=Path)
args = parser.parse_args()

config = yaml.safe_load(args.config.read_text())
project = args.config.resolve().parent.parent
root = project / config["artifact_root"]
base_root = root / "nextday_fixed81" / f"task={args.task}"
base_manifest = base_root / "manifest.json"
base_validation = base_root / "validation.json"
if not base_manifest.is_file() or json.loads(base_validation.read_text()).get("status") != "passed":
    raise SystemExit("canonical next-day inputs are absent or unvalidated")
destination = args.output_root or root / "nextday_robust_fixed81" / f"task={args.task}"
if destination.exists():
    raise SystemExit(f"refusing to overwrite robust input layer: {destination}")
daily_root = root / "observations_fixed81_daily"
members_path = root / "reference/fixed_universe/members.parquet"
members = pl.read_parquet(members_path).sort("ts_code")["ts_code"].to_list()
horizon = None if args.task == "daily2daily" else int(args.task.removeprefix("intraday").removesuffix("m2daily"))
intraday_root = None if horizon is None else root / "observations_fixed81_zero_flags" / f"horizon={horizon}"
epsilon = float(config["epsilon"])
quantiles = [float(value) for value in config["quantiles"]]
inputs = [args.config, base_manifest, base_validation, daily_root / "manifest.json", daily_root / "validation.json",
          members_path, Path(__file__), Path(__file__).resolve().parent.parent / "src/intraday_volatility/fixed81_nextday_robust.py"]
feature_schema = None
for code in members:
    base_path = base_root / f"stock={code}" / "rows.parquet"
    daily_path = daily_root / f"stock={code}" / "observations.parquet"
    base = pl.read_parquet(base_path).sort("trade_date")
    daily = pl.read_parquet(daily_path).sort("trade_date")
    components = None
    local_inputs = [base_path, daily_path]
    if horizon is not None:
        observation_path = intraday_root / f"stock={code}" / "observations.parquet"
        raw_paths = sorted((root / "intervals_by_stock" / f"ts_code={code}").glob("*.parquet"))
        if not raw_paths:
            raise FileNotFoundError(f"raw interval shards absent for {code}")
        components = align_intraday_components(
            pl.read_parquet(observation_path), pl.read_parquet(raw_paths), horizon=horizon,
            epsilon=epsilon, quantiles=quantiles,
        )
        local_inputs.extend([observation_path, *raw_paths])
    shar, shar_names = robust_feature_frame(base, daily, model="shar", scheme="augmented",
                                            epsilon=epsilon, quantiles=quantiles,
                                            intraday_components=components)
    harq, harq_names = robust_feature_frame(base, daily, model="harq", scheme="augmented",
                                            epsilon=epsilon, quantiles=quantiles,
                                            intraday_components=components)
    metadata = ["trade_date", "target_trade_date", "ts_code", "target_daily_log_rv", "sample_eligible"]
    market_names = [name for name in shar_names if name.startswith("har_market_")]
    own_shar = [name for name in shar_names if name.startswith("shar_")]
    own_harq = [name for name in harq_names if name.startswith("harq_")]
    output = shar.select(metadata + own_shar + market_names).join(
        harq.select(["trade_date", "ts_code"] + own_harq), on=["trade_date", "ts_code"], validate="1:1"
    ).select(metadata + own_shar + own_harq + market_names)
    schema = {"shar": own_shar, "harq": own_harq, "market": market_names}
    if feature_schema is None:
        feature_schema = schema
    elif feature_schema != schema:
        raise RuntimeError(f"robust feature schema differs for {code}")
    path = destination / f"stock={code}" / "rows.parquet"
    atomic_parquet(output, path)
    inputs.extend(local_inputs)

assert feature_schema is not None
atomic_json({
    "identity": {
        "asset": "paper_supplement_fixed81_nextday_shar_harq_inputs",
        "task": args.task,
        "target": "next_complete_daily_log_rv",
        "equations": {"shar": "paper Eq. (25)-(26)", "harq": "paper Eq. (27)-(28)"},
        "component_preprocessing": "author_global_ffill_full_sample_clip; semi-RV log; RQ level",
        "rq_interaction": "log_rv_times_sqrt_rq",
        "augmented": "inclusive-market HAR volatility channel; paper does not define market semi-RV/RQ",
        "provenance": "paper_supplement_no_author_script",
    },
    "stocks": len(members), "rows_per_stock": pl.read_parquet(destination / f"stock={members[0]}" / "rows.parquet").height,
    "feature_schema": feature_schema,
    "input_hashes": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},
}, destination / "manifest.json")
print(json.dumps({"task": args.task, "stocks": len(members), "feature_schema": {k: len(v) for k, v in feature_schema.items()}}))
