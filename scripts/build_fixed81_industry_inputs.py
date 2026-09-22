"""Build auditable static-industry membership and per-stock LOO RV inputs."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import polars as pl
import yaml

from intraday_volatility.fixed81_industry import (
    leave_one_out_industry_market,
    load_industry_mapping,
)
from intraday_volatility.io import atomic_json, atomic_parquet


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


parser = argparse.ArgumentParser()
parser.add_argument("--config", type=Path, default=Path("configs/author_v3.yaml"))
parser.add_argument("--horizon", type=int, choices=[10, 30, 60], default=30)
parser.add_argument("--minimum-industry-size", type=int, default=2)
parser.add_argument("--output-root", type=Path)
args = parser.parse_args()

cfg = yaml.safe_load(args.config.read_text())
root = Path(cfg["artifact_root"])
obs = root / cfg["fixed_observation_directory"] / f"horizon={args.horizon}"
destination = args.output_root or root / "industry_inputs" / f"horizon={args.horizon}"
if destination.exists():
    raise SystemExit(f"refuse to overwrite existing industry inputs: {destination}")

mapping = load_industry_mapping(root, args.minimum_industry_size)
codes = mapping["ts_code"].to_list()
paths = {code: obs / f"stock={code}" / "observations.parquet" for code in codes}
if any(not path.is_file() for path in paths.values()):
    raise SystemExit("missing fixed81 observation input")
frames = {code: pl.read_parquet(path) for code, path in paths.items()}
industry_market = leave_one_out_industry_market(frames, mapping)

destination.mkdir(parents=True)
atomic_parquet(mapping, destination / "members.parquet")
for code, frame in industry_market.items():
    atomic_parquet(frame, destination / f"stock={code}" / "industry_loo_observations.parquet")

groups = (
    mapping.group_by("industry")
    .agg(pl.col("ts_code").sort().alias("stocks"), pl.first("industry_size").alias("size"))
    .sort(["size", "industry"], descending=[True, False])
)
atomic_json(
    {
        "asset": "fixed81_static_industry_loo_inputs_v1",
        "horizon": args.horizon,
        "minimum_industry_size": args.minimum_industry_size,
        "stocks": len(codes),
        "industries": groups.height,
        "excluded_singleton_stocks": 81 - len(codes),
        "industry_definition": "reference/instruments.parquet static industry field",
        "aggregation": "leave-one-out arithmetic mean of peer log_rv after baseline preprocessing",
        "groups": groups.to_dicts(),
        "input_hashes": {
            str(root / "reference/fixed_universe/members.parquet"): digest(root / "reference/fixed_universe/members.parquet"),
            str(root / "reference/instruments.parquet"): digest(root / "reference/instruments.parquet"),
            **{str(path): digest(path) for path in paths.values()},
        },
    },
    destination / "manifest.json",
)
print({"stocks": len(codes), "industries": groups.height, "destination": str(destination)})
