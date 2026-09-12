"""Sequential, resumable executor for the preregistered research_v2 matrix.

It deliberately runs one experiment at a time: feature panels are large and
the workstation has a 24 GiB memory budget. Existing prediction files are a
completion checkpoint, not an invitation to silently overwrite results.
"""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

from intraday_volatility.config import load_settings
from intraday_volatility.experiments_v2 import run_experiment, EXPERIMENT_DIR


POOLS = ("csi300", "csi500", "union", "liquid100")
HORIZONS = (10, 30, 60)
MODELS = ("har", "ols", "lasso", "xgboost")
SCHEMES = ("single", "universal", "augmented")
YEARS = (2022, 2023, 2024, 2025, 2026)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/research.yaml"))
    parser.add_argument("--pools", nargs="+", choices=POOLS, default=list(POOLS))
    parser.add_argument("--horizons", nargs="+", type=int, choices=HORIZONS, default=list(HORIZONS))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--schemes", nargs="+", choices=SCHEMES, default=list(SCHEMES))
    parser.add_argument("--years", nargs="+", type=int, choices=YEARS, default=list(YEARS))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    settings = load_settings(args.config)
    planned = 0
    completed = 0
    for pool, horizon, model, scheme, year in product(args.pools, args.horizons, args.models, args.schemes, args.years):
        destination = (settings.research_v2 / EXPERIMENT_DIR / f"pool={pool}" / f"horizon={horizon}" /
                       f"model={model}" / f"scheme={scheme}" / f"test_year={year}" / "predictions.parquet")
        planned += 1
        if destination.exists() and not args.overwrite:
            completed += 1
            print(f"skip {pool} h{horizon} {model} {scheme} {year}", flush=True)
            continue
        print(f"run {pool} h{horizon} {model} {scheme} {year}", flush=True)
        if not args.dry_run:
            run_experiment(settings, pool=pool, horizon=horizon, model=model, scheme=scheme, test_year=year)
    print({"planned": planned, "already_completed": completed})


if __name__ == "__main__":
    main()
