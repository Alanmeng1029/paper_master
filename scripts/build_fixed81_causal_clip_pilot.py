"""Build fixed81 30-minute observations with each window's training-only bounds."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from intraday_volatility.author_protocol import author_transform
from intraday_volatility.fixed81_contract import fitting_windows


KEYS = ["trade_date", "session", "time_block"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/author_v3.yaml"))
    p.add_argument("--window-index", type=int, default=0)
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    root = Path(cfg["artifact_root"])
    if not 0 <= args.window_index < 5:
        raise ValueError("window-index must be in 0..4")
    out_root = root / ("causal_clip_pilot_30m" if args.window_index == 0 else
                       f"causal_clip_window_{args.window_index}")
    obs_root = out_root / "observations/horizon=30"
    obs_root.mkdir(parents=True, exist_ok=True)
    calendar = (pl.read_parquet(root / "reference/trading_calendar.parquet")
                .filter(pl.col("is_observed_market_day")).sort("trade_date"))["trade_date"].to_list()
    windows = list(fitting_windows(len(calendar), int(cfg["initial_train_days"]), int(cfg["update_days"])))
    start, end, finish = windows[args.window_index]
    first_test = calendar[end]
    if args.window_index == 0 and str(first_test) != "2022-03-17":
        raise ValueError("first fitting window differs from frozen experiment")
    codes = (pl.read_parquet(root / "reference/fixed_universe/members.parquet")
             .sort("ts_code"))["ts_code"].to_list()
    if len(codes) != 81:
        raise ValueError("fixed81 membership changed")
    baseline = root / "observations_fixed81_zero_flags/horizon=30"
    sums = np.zeros(len(calendar) * 8, dtype=np.float64)
    counts = np.zeros(len(calendar) * 8, dtype=np.int32)
    bounds = []
    inventory = []
    for code in codes:
        obs_path = baseline / f"stock={code}" / "observations.parquet"
        obs = pl.read_parquet(obs_path).sort("trade_date", "slot")
        if obs.height != len(calendar) * 8 or obs["ts_code"].n_unique() != 1:
            raise ValueError(f"observation grid changed for {code}")
        shard_files = sorted((root / "intervals_by_stock" / f"ts_code={code}").glob("*.parquet"))
        if not shard_files:
            raise FileNotFoundError(f"raw stock interval shards absent for {code}")
        raw = (pl.scan_parquet(shard_files, hive_partitioning=False)
               .filter(pl.col("horizon_minutes") == 30)
               .select(KEYS + ["rv_1m", "structural_complete"])
               .collect(engine="streaming"))
        if raw.unique(KEYS).height != raw.height:
            raise ValueError(f"duplicate raw intervals for {code}")
        joined = obs.join(raw, on=KEYS, how="left", validate="1:1")
        structural = joined["structural_complete"].fill_null(False)
        if not structural.equals(joined["is_observed"]):
            raise ValueError(f"raw structural completeness differs from observation flag for {code}")
        values = joined["rv_1m"].to_numpy()
        values[~joined["is_observed"].to_numpy()] = np.nan
        fit_mask = ((joined["trade_date"] >= calendar[start]) & (joined["trade_date"] < first_test)).to_numpy()
        transformed, limits = author_transform(values, clip=True, fit_mask=fit_mask)
        if limits is None or not np.isfinite(transformed).all():
            raise ValueError(f"causal clipping produced missing or invalid RV for {code}")
        raw_ffilled, _ = author_transform(values, clip=False)
        if not np.array_equal(raw_ffilled == 0, joined["rv_zero_before_clip"].to_numpy()):
            raise ValueError(f"zero RV flags differ from the native producer for {code}")
        own = np.log(transformed + float(cfg["epsilon"]))
        if not np.isfinite(own).all():
            raise ValueError(f"nonfinite causal log RV for {code}")
        sums += own
        counts += 1
        dest = obs_root / f"stock={code}" / "observations.parquet"
        dest.parent.mkdir(parents=True, exist_ok=True)
        obs.with_columns(pl.Series("log_rv", own)).write_parquet(dest, compression="zstd")
        bounds.append({"ts_code": code, "train_start": str(calendar[start]), "first_test": str(first_test),
                       "fit_observations": int(np.isfinite(raw_ffilled[fit_mask]).sum()),
                       "lower_rv": limits[0], "upper_rv": limits[1]})
        inventory.append({"ts_code": code, "raw_shard_files": len(shard_files),
                          "base_observation_sha256": sha256(obs_path)})
    if not np.all(counts == 81):
        raise ValueError("causal market average is not based on all fixed members")
    keys = (pl.read_parquet(baseline / f"stock={codes[0]}" / "observations.parquet")
            .sort("trade_date", "slot").select("trade_date", "slot", "session", "time_block"))
    keys.with_columns(pl.Series("market_log_rv", sums / counts)) \
        .write_parquet(obs_root / "market_observations.parquet", compression="zstd")
    pl.DataFrame(bounds).write_csv(out_root / "clipping_bounds.csv")
    (out_root / "input_inventory.json").write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + "\n")
    obs_manifest = {"asset": "author_v3_fixed81_observations", "rows": 81 * len(calendar) * 8,
                    "first_date": str(calendar[0]), "last_date": str(calendar[-1]), "stocks": 81,
                    "config": {"protocol": "window_training_only_clip_v1",
                               "fixed_universe_id": cfg["fixed_universe"]["id"],
                               "horizon_minutes": 30,
                               "preprocessing": "raw RV ffill then train-window 0.001/0.999 clip then log",
                               "market": "inclusive_equal_weight_fixed81_causal_log_rv",
                               "target_policy": "next_grid_bin",
                               "zero_flag": "same raw ffill zero flags as formal baseline"},
                    "first_test": str(first_test), "window_index": args.window_index, "fit_days": end - start,
                    "test_days": finish - end, "member_file": "reference/fixed_universe/members.parquet"}
    (obs_root / "manifest.json").write_text(json.dumps(obs_manifest, ensure_ascii=False, indent=2) + "\n")
    pilot_config = dict(cfg)
    pilot_config["fixed_observation_directory"] = f"{out_root.name}/observations"
    pilot_config["fixed_experiment_directory"] = f"{out_root.name}/experiments"
    (out_root / "pilot_config.yaml").write_text(yaml.safe_dump(pilot_config, allow_unicode=True, sort_keys=False))
    print(json.dumps({"output": str(obs_root), "stocks": len(codes), "first_test": str(first_test),
                      "fit_days": end - start, "test_days": finish - end}, ensure_ascii=False))


if __name__ == "__main__":
    main()
