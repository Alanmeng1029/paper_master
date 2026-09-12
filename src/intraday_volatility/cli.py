from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path

from .audit import export_sample
from .config import load_settings
from .features import build_features
from .model import train_har
from .reference import build_reference
from .rv import build_rv
from .research_v2 import build_intervals, build_liquid100, build_research_reference
from .features_v2 import build_features_v2, POOLS
from .experiments_v2 import run_experiment, summarize_experiments
from .author_protocol import load_author_config
from .data_v3 import build_v3_reference, build_v3_intervals, build_v3_liquid100, build_v3_fixed_universe, build_v3_fixed_observations, build_v3_stock_shards, prepare_observations
from .author_models import run_author_experiment


def parse_day(value: str) -> date:
    return date.fromisoformat(value)


def main() -> None:
    parser = argparse.ArgumentParser(prog="intraday-vol")
    parser.add_argument("--config", type=Path, default=Path("configs/research.yaml"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("reference", help="Build reference assets and stock-pool anomaly tables")
    rv = commands.add_parser("rv", help="Build 5-minute base and 30-minute RV panels")
    rv.add_argument("--start", type=parse_day, required=True)
    rv.add_argument("--end", type=parse_day, required=True)
    rv.add_argument("--replace", action="store_true")
    sample = commands.add_parser("sample", help="Export a Polars/NumPy return calculation audit sample")
    sample.add_argument("--date", type=parse_day, required=True)
    sample.add_argument("--symbol", required=True)
    features = commands.add_parser("features", help="Build causal feature panel from completed RV panels")
    features.add_argument("--panel-root", type=Path, help="Override the default Python RV panel root")
    features.add_argument("--output-root", type=Path, help="Destination for the generated feature panel")
    train = commands.add_parser("train-har", help="Run transparent Single/Universal/Augmented linear baseline")
    train.add_argument("--train-end", required=True)
    train.add_argument("--test-start", required=True)
    train.add_argument("--test-end", required=True)
    train.add_argument("--feature-source", type=Path, help="Override the default feature panel")
    reference_v2 = commands.add_parser("research-v2-reference", help="Build corrected formal-study references")
    intervals_v2 = commands.add_parser("research-v2-intervals", help="Build corrected 10/30/60-minute interval panels")
    intervals_v2.add_argument("--start", type=parse_day, required=True)
    intervals_v2.add_argument("--end", type=parse_day, required=True)
    intervals_v2.add_argument("--replace", action="store_true")
    commands.add_parser("research-v2-liquid100", help="Build point-in-time monthly liquid-100 pool")
    features_v2 = commands.add_parser("research-v2-features", help="Build point-in-time causal v2 features")
    features_v2.add_argument("--pool", choices=POOLS, required=True)
    features_v2.add_argument("--horizon", type=int, choices=[10, 30, 60], required=True)
    experiment_v2 = commands.add_parser("research-v2-experiment", help="Run one formal annual OOS experiment")
    experiment_v2.add_argument("--pool", choices=POOLS, required=True)
    experiment_v2.add_argument("--horizon", type=int, choices=[10, 30, 60], required=True)
    experiment_v2.add_argument("--model", choices=["har", "ols", "lasso", "xgboost", "mlp", "lstm"], required=True)
    experiment_v2.add_argument("--scheme", choices=["single", "universal", "augmented"], required=True)
    experiment_v2.add_argument("--test-year", type=int, choices=[2022, 2023, 2024, 2025, 2026], required=True)
    experiment_v2.add_argument("--feature-source", type=Path, help="Use a parity-validated Rust feature parquet")
    commands.add_parser("research-v2-summary", help="Write a combined v2 experiment CSV summary")
    reference_v3 = commands.add_parser("author-v3-reference", help="Copy and fingerprint reusable reference assets")
    intervals_v3 = commands.add_parser("author-v3-intervals", help="Migrate validated interval RV and add v3 statistics")
    intervals_v3.add_argument("--start", type=parse_day, required=True)
    intervals_v3.add_argument("--end", type=parse_day, required=True)
    commands.add_parser("author-v3-liquid100", help="Build the month-start prior-60-day Liquid100 pool")
    commands.add_parser("author-v3-fixed-universe", help="Freeze the configured full-history fixed A-share baseline universe")
    fixed_observations = commands.add_parser("author-v3-fixed-observations", help="Produce and validate Rust fixed81 canonical observations")
    fixed_observations.add_argument("--horizon", type=int, choices=[10, 30, 60], required=True)
    fixed_observations.add_argument("--model", choices=["har", "ols", "lasso", "mlp", "xgboost"], default="ols")
    commands.add_parser("author-v3-shard", help="Repartition v3 intervals by stock within the configured memory budget")
    prepare_v3 = commands.add_parser("author-v3-prepare", help="Prepare author-protocol observations by stock")
    prepare_v3.add_argument("--pool", choices=POOLS, required=True)
    prepare_v3.add_argument("--horizon", type=int, choices=[10, 30, 60, 240], required=True)
    prepare_v3.add_argument("--model", choices=["har", "ols", "lasso", "mlp", "xgboost", "lstm", "shar", "harq"], required=True)
    prepare_v3.add_argument("--cutoff", type=parse_day)
    experiment_v3 = commands.add_parser("author-v3-experiment", help="Run author-protocol OLS/HAR/LASSO walk-forward experiment")
    experiment_v3.add_argument("--pool", choices=POOLS, required=True)
    experiment_v3.add_argument("--horizon", type=int, choices=[10, 30, 60, 240], required=True)
    experiment_v3.add_argument("--model", choices=["har", "ols", "lasso"], required=True)
    experiment_v3.add_argument("--scheme", choices=["single", "universal", "augmented"], required=True)
    args = parser.parse_args()
    if args.command.startswith("author-v3-"):
        author = load_author_config(args.config)
        if args.command == "author-v3-reference": result = build_v3_reference(author)
        elif args.command == "author-v3-intervals": result = build_v3_intervals(author, args.start, args.end)
        elif args.command == "author-v3-liquid100": result = build_v3_liquid100(author)
        elif args.command == "author-v3-fixed-universe": result = build_v3_fixed_universe(author)
        elif args.command == "author-v3-fixed-observations": result = build_v3_fixed_observations(author, args.horizon, args.model)
        elif args.command == "author-v3-shard": result = build_v3_stock_shards(author)
        elif args.command == "author-v3-prepare": result = prepare_observations(author, args.pool, args.horizon, args.model, cutoff=args.cutoff)
        else: result = run_author_experiment(author, pool=args.pool, horizon=args.horizon, model=args.model, scheme=args.scheme)
        print(json.dumps(result, ensure_ascii=False, default=str))
        return
    settings = load_settings(args.config)
    if args.command == "reference": result = build_reference(settings)
    elif args.command == "rv": result = build_rv(settings, args.start, args.end, replace=args.replace)
    elif args.command == "sample": result = export_sample(settings, args.date, args.symbol)
    elif args.command == "features": result = build_features(settings, panel_root=args.panel_root, output_root=args.output_root)
    elif args.command == "train-har": result = train_har(settings, args.train_end, args.test_start, args.test_end, feature_source=args.feature_source)
    elif args.command == "research-v2-reference": result = build_research_reference(settings)
    elif args.command == "research-v2-intervals": result = build_intervals(settings, args.start, args.end, replace=args.replace)
    elif args.command == "research-v2-liquid100": result = build_liquid100(settings)
    elif args.command == "research-v2-features": result = build_features_v2(settings, args.pool, args.horizon)
    elif args.command == "research-v2-experiment": result = run_experiment(settings, pool=args.pool, horizon=args.horizon, model=args.model, scheme=args.scheme, test_year=args.test_year, feature_source=str(args.feature_source) if args.feature_source else None)
    else: result = summarize_experiments(settings)
    print(json.dumps(result, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
