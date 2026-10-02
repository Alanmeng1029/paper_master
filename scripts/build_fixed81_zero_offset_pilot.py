"""Per-window training-only positive-RV offset for fixed81 LSTM sensitivity."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from intraday_volatility.fixed81_contract import fitting_windows


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--window-index", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.window_index < 5:
        raise ValueError("window-index must be in 0..4")
    root = Path("artifacts/research_v3_author")
    source_family = "causal_clip_pilot_30m" if args.window_index == 0 else f"causal_clip_window_{args.window_index}"
    output_family = "causal_clip_offset_pilot_30m" if args.window_index == 0 else f"causal_clip_offset_window_{args.window_index}"
    source = root / source_family / "observations_mps/horizon=30"
    output = root / output_family
    dest = output / "observations_mps/horizon=30"
    config_path = Path("configs") / ("causal_clip_offset_pilot_mps.yaml" if args.window_index == 0 else
                                    f"causal_clip_offset_window_{args.window_index}_mps.yaml")
    if output.exists() or config_path.exists():
        raise FileExistsError("zero-offset pilot outputs already exist")
    calendar = (pl.read_parquet(root / "reference/trading_calendar.parquet")
                .filter(pl.col("is_observed_market_day")).sort("trade_date"))["trade_date"].to_list()
    start, end, _ = list(fitting_windows(len(calendar), 1000, 250))[args.window_index]
    train_start, first_test = calendar[start], calendar[end]
    if args.window_index == 0 and str(first_test) != "2022-03-17":
        raise ValueError("first window differs from frozen experiment")
    codes = pl.read_parquet(root / "reference/fixed_universe/members.parquet")["ts_code"].sort().to_list()
    if len(codes) != 81:
        raise ValueError("fixed81 inventory changed")
    raw_paths = [path for code in codes for path in sorted((root / "intervals_by_stock" /
                  f"ts_code={code}").glob("*.parquet"))]
    positive = (pl.scan_parquet(raw_paths, hive_partitioning=False)
                .filter((pl.col("horizon_minutes") == 30) &
                        (pl.col("trade_date") >= train_start) &
                        (pl.col("trade_date") < first_test) &
                        pl.col("structural_complete") & (pl.col("rv_1m") > 0))
                .select("rv_1m").collect(engine="streaming"))["rv_1m"].to_numpy()
    if len(positive) < 100_000 or not (np.isfinite(positive).all() and (positive > 0).all()):
        raise ValueError("invalid positive training RV distribution")
    offset = float(np.quantile(positive, .01, method="linear"))
    if not np.isfinite(offset) or offset <= 0:
        raise ValueError("training-derived offset must be positive")
    dest.mkdir(parents=True)
    sums = np.zeros(len(calendar) * 8, dtype=np.float64)
    hashes = {str(source / "manifest.json"): sha256(source / "manifest.json")}
    for code in codes:
        path = source / f"stock={code}/observations.parquet"
        obs = pl.read_parquet(path).sort("trade_date", "slot")
        if obs.height != len(sums):
            raise ValueError(f"observation grid differs for {code}")
        old = obs["log_rv"].to_numpy()
        rv_clipped = np.maximum(np.exp(old) - 1e-16, 0)
        shifted = np.log(rv_clipped + offset)
        if not np.isfinite(shifted).all():
            raise ValueError("nonfinite shifted log RV")
        sums += shifted
        stock_dir = dest / f"stock={code}"
        stock_dir.mkdir()
        obs.with_columns(pl.Series("log_rv", shifted)).write_parquet(
            stock_dir / "observations.parquet", compression="zstd")
        hashes[str(path)] = sha256(path)
    keys = pl.read_parquet(source / f"stock={codes[0]}/observations.parquet") \
        .sort("trade_date", "slot").select("trade_date", "slot", "session", "time_block")
    keys.with_columns(pl.Series("market_log_rv", sums / len(codes))) \
        .write_parquet(dest / "market_observations.parquet", compression="zstd")
    manifest = json.loads((source / "manifest.json").read_text())
    manifest["source_manifest_sha256"] = hashes[str(source / "manifest.json")]
    manifest["config"]["preprocessing"] = "training-only clip, then log(clipped RV + pooled training positive-RV q01)"
    manifest["config"]["market"] = "inclusive_equal_weight_fixed81_offset_log_rv"
    manifest["config"]["offset_quantile"] = .01
    manifest["config"]["offset_rv"] = offset
    manifest["config"]["offset_training_start"] = str(train_start)
    manifest["config"]["offset_training_end_exclusive"] = str(first_test)
    (dest / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    source_config = Path("configs/causal_clip_pilot_origin_only_mps.yaml") if args.window_index == 0 else Path(
        f"configs/causal_clip_window_{args.window_index}_mps.yaml")
    config = yaml.safe_load(source_config.read_text())
    config["fixed_observation_directory"] = f"{output_family}/observations_mps"
    config["fixed_experiment_directory"] = f"{output_family}/" + (
        "lstm_origin_only" if args.window_index == 0 else "lstm_origin_and_target")
    if args.window_index != 0:
        config["zero_rv_policy"] = "origin-and-target"
    config_path.write_text(f"# Window {args.window_index} training-derived positive-RV offset.\n" +
                           yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
    (output / "offset_manifest.json").write_text(json.dumps({
        "script_sha256": sha256(Path(__file__)), "source_hashes": hashes,
        "training_start": str(train_start), "first_test": str(first_test),
        "window_index": args.window_index,
        "training_positive_rv_count": len(positive),
        "offset_rule": "pooled raw observed positive 30m RV q01, numpy linear",
        "offset_rv": offset, "stocks": len(codes),
        "market_observation_sha256": sha256(dest / "market_observations.parquet"),
    }, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": str(output), "offset_rv": offset,
                      "training_positive_rv_count": len(positive)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
