"""Train leakage-audited fixed81 next-block XGBoost models."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np
import polars as pl
import xgboost as xgb
import yaml

from intraday_volatility.fixed81_checkpoint import verify_identity, verify_window
from intraday_volatility.fixed81_contract import fitting_windows, validate_features
from intraday_volatility.fixed81_neural_data import split_for_neural
from intraday_volatility.io import atomic_json, atomic_parquet


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def new_model(config: dict, *, estimators: int, early_stopping: bool, threads: int) -> xgb.XGBRegressor:
    kwargs = {
        "n_estimators": estimators,
        "max_depth": int(config["xgb_max_depth"]),
        "learning_rate": float(config["xgb_learning_rate"]),
        "tree_method": "hist",
        "random_state": int(config["seed"]),
        "n_jobs": threads,
        "objective": "reg:squarederror",
    }
    if early_stopping:
        kwargs["early_stopping_rounds"] = int(config["patience"])
    return xgb.XGBRegressor(**kwargs)


def fit_one(
    train: pl.DataFrame,
    validation: pl.DataFrame,
    columns: list[str],
    config: dict,
    threads: int,
) -> tuple[xgb.XGBRegressor, dict]:
    train_x = np.asarray(train.select(columns).to_numpy(), dtype=np.float32)
    train_y = np.asarray(train["target_log_rv"].to_numpy(), dtype=np.float32)
    valid_x = np.asarray(validation.select(columns).to_numpy(), dtype=np.float32)
    valid_y = np.asarray(validation["target_log_rv"].to_numpy(), dtype=np.float32)
    selector = new_model(config, estimators=int(config["xgb_estimators"]), early_stopping=True, threads=threads)
    selector.fit(train_x, train_y, eval_set=[(valid_x, valid_y)], verbose=False)
    best_index = int(selector.best_iteration)
    history = [float(value) for value in selector.evals_result()["validation_0"]["rmse"]]
    selected_trees = best_index + 1
    if not 1 <= selected_trees <= int(config["xgb_estimators"]):
        raise ValueError("invalid selected XGBoost tree count")
    combined_x = np.concatenate((train_x, valid_x), axis=0)
    combined_y = np.concatenate((train_y, valid_y), axis=0)
    final = new_model(config, estimators=selected_trees, early_stopping=False, threads=threads)
    final.fit(combined_x, combined_y, verbose=False)
    return final, {
        "selected_trees": selected_trees,
        "best_iteration_zero_based": best_index,
        "best_validation_rmse": history[best_index],
        "selection_rounds_run": len(history),
        "validation_rmse_by_round": history,
        "refit_rows": int(combined_x.shape[0]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/author_v3.yaml"))
    parser.add_argument("--scheme", choices=["single", "universal", "augmented"], required=True)
    parser.add_argument("--horizon", type=int, choices=[10, 30, 60], required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--model-workers", type=int, default=1,
                        help="concurrent independent models for the Single scheme")
    parser.add_argument("--upgrade-resume-implementation", action="store_true",
                        help="reuse verified windows made by the serial version")
    parser.add_argument("--max-windows", type=int)
    parser.add_argument("--max-stocks", type=int)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.threads, args.model_workers, args.max_windows or 1, args.max_stocks or 1) < 1:
        raise SystemExit("thread and execution bounds must be positive")
    if args.scheme != "single" and args.model_workers != 1:
        raise SystemExit("pooled XGBoost has one model; --model-workers must be 1")
    bounded = args.max_windows is not None or args.max_stocks is not None
    if bounded and args.output_root is None and not args.dry_run:
        raise SystemExit("bounded runs require --output-root")

    config = yaml.safe_load(args.config.read_text())
    locked = {
        "xgb_learning_rate": 0.1,
        "xgb_max_depth": 10,
        "xgb_estimators": 2000,
        "patience": 10,
        "validation_days": 250,
        "seed": 42,
    }
    for key, expected in locked.items():
        if config.get(key) != expected:
            raise SystemExit(f"configuration differs from locked appendix-B XGBoost: {key}")
    project = args.config.resolve().parent.parent
    root = project / config["artifact_root"]
    horizon = args.horizon
    bins = 240 // horizon
    observation_root = root / config["fixed_observation_directory"] / f"horizon={horizon}"
    observation_manifest_path = observation_root / "manifest.json"
    observation_manifest = json.loads(observation_manifest_path.read_text())
    if (
        observation_manifest.get("asset") != "author_v3_fixed81_observations"
        or observation_manifest.get("config", {}).get("fixed_universe_id") != config["fixed_universe"]["id"]
        or observation_manifest.get("config", {}).get("horizon_minutes") != horizon
        or observation_manifest.get("config", {}).get("zero_flag") != "author_ffill_rv_equals_zero_before_clip_v1"
    ):
        raise SystemExit("wrong fixed81 observation contract")
    if config.get("zero_rv_policy") != "origin-and-target":
        raise SystemExit("next-block XGBoost requires the confirmed origin-and-target zero mask")

    members_path = root / "reference/fixed_universe/members.parquet"
    all_members = pl.read_parquet(members_path).sort("ts_code")["ts_code"].to_list()
    if len(all_members) != 81 or len(set(all_members)) != 81:
        raise SystemExit("wrong fixed81 inventory")
    members = all_members[: args.max_stocks] if args.max_stocks else all_members
    observation_paths = [observation_root / f"stock={code}" / "observations.parquet" for code in all_members]
    if any(not path.is_file() for path in observation_paths):
        raise SystemExit("fixed81 observation inventory is incomplete")
    calendar_path = root / "reference/trading_calendar.parquet"
    calendar = (
        pl.read_parquet(calendar_path)
        .filter(pl.col("is_observed_market_day"))
        .sort("trade_date")["trade_date"]
        .to_list()
    )
    windows = list(fitting_windows(len(calendar), int(config["initial_train_days"]), int(config["update_days"])))
    if args.max_windows:
        windows = windows[: args.max_windows]
    width = 20 * bins * (2 if args.scheme == "augmented" else 1)
    columns = [f"f_{index:04}" for index in range(width)]
    if args.dry_run:
        print(
            json.dumps(
                {
                    "model": "xgboost",
                    "scheme": args.scheme,
                    "horizon": horizon,
                    "stocks": len(members),
                    "windows": len(windows),
                    "features": width,
                    "threads": args.threads,
                    "model_workers": args.model_workers,
                    "validation_days": int(config["validation_days"]),
                    "model_inventory_per_window": len(members) if args.scheme == "single" else 1,
                }
            )
        )
        return

    binary = project / "rust/target/release/intraday-vol-features-v3-rust"
    market_path = observation_root / "market_observations.parquet"
    sources = [
        args.config.resolve(),
        Path(__file__).resolve(),
        binary,
        market_path,
        members_path,
        calendar_path,
        observation_manifest_path,
        project / "src/intraday_volatility/fixed81_contract.py",
        project / "src/intraday_volatility/fixed81_neural_data.py",
        project / "src/intraday_volatility/fixed81_checkpoint.py",
        *observation_paths,
    ]
    hashes = {str(path): digest(path) for path in sources}
    identity = json.loads(
        json.dumps(
            {
                "hashes": hashes,
                "members": members,
                "scheme": args.scheme,
                "horizon": horizon,
                "windows": windows,
                "features": columns,
                "threads": args.threads,
                "model_workers": args.model_workers,
                "seed": int(config["seed"]),
                "learning_rate": float(config["xgb_learning_rate"]),
                "max_depth": int(config["xgb_max_depth"]),
                "max_estimators": int(config["xgb_estimators"]),
                "early_stopping_rounds": int(config["patience"]),
                "validation_days": int(config["validation_days"]),
                "xgboost": xgb.__version__,
                "numpy": np.__version__,
                "python": sys.version,
            }
        )
    )
    destination = args.output_root or (
        root / "experiments_fixed81" / "model=xgboost" / f"scheme={args.scheme}" / f"horizon={horizon}"
    )
    if destination.exists():
        if not args.resume:
            raise SystemExit(f"existing run requires --resume: {destination}")
        saved_identity = json.loads((destination / "run.json").read_text()).get("identity")
        if args.upgrade_resume_implementation:
            saved = copy.deepcopy(saved_identity)
            requested = copy.deepcopy(identity)
            trainer = str(Path(__file__).resolve())
            saved["hashes"].pop(trainer, None)
            requested["hashes"].pop(trainer, None)
            saved.pop("model_workers", None)
            requested.pop("model_workers", None)
            verify_identity(saved, requested)
        else:
            verify_identity(saved_identity, identity)
    else:
        destination.mkdir(parents=True)
    atomic_json({"status": "running", "identity": identity}, destination / "run.json")

    started = time.perf_counter()
    all_predictions = []
    window_audits = []
    sample_audits = []
    with tempfile.TemporaryDirectory(prefix="fixed81-xgboost-") as temporary_name:
        temporary = Path(temporary_name)
        feature_paths = {}
        feature_scheme = "augmented" if args.scheme == "augmented" else "universal"
        for code in members:
            feature_path = temporary / f"{code}.parquet"
            subprocess.run(
                [
                    str(binary),
                    "--input",
                    str(observation_root / f"stock={code}" / "observations.parquet"),
                    "--market-input",
                    str(market_path),
                    "--output",
                    str(feature_path),
                    "--horizon",
                    str(horizon),
                    "--model",
                    "xgboost",
                    "--scheme",
                    feature_scheme,
                    "--zero-policy",
                    "origin-and-target",
                ],
                check=True,
                capture_output=True,
            )
            feature_paths[code] = feature_path

        for window_index, (start, end, finish) in enumerate(windows):
            window_root = destination / f"window={window_index}"
            complete_path = window_root / "complete.json"
            if complete_path.is_file():
                complete = json.loads(complete_path.read_text())
                verify_window(window_root, complete["output_hashes"])
                models = json.loads((window_root / "models.json").read_text())["models"]
                for model in models:
                    if digest(window_root / model["model_path"]) != model["model_hash"]:
                        raise SystemExit("corrupt resumed XGBoost model")
                all_predictions.append(pl.read_parquet(window_root / "predictions.parquet"))
                sample_audits.extend(json.loads((window_root / "sample_audit.json").read_text()))
                window_audits.append(complete)
                print(json.dumps({"window": window_index, "status": "reused_verified"}), flush=True)
                continue

            before = time.perf_counter()
            parts_by_code = {}
            local_audits = []

            def load_parts(code):
                frame = pl.read_parquet(feature_paths[code])
                if sorted(name for name in frame.columns if name.startswith("f_")) != columns:
                    raise ValueError("wrong XGBoost feature order or width")
                validate_features(frame, code, calendar, bins, columns)
                parts, audits = split_for_neural(
                    frame,
                    calendar,
                    start,
                    end,
                    finish,
                    bins,
                    int(config["validation_days"]),
                )
                return parts, [{**row, "window": window_index} for row in audits]

            # A Single run has 81 independent models and never needs all stocks'
            # expanded lag matrices resident together.  Stream each stock inside
            # its worker; pooled schemes still require a shared cross-stock fit.
            if args.scheme != "single":
                for code in members:
                    parts, audits = load_parts(code)
                    parts_by_code[code] = parts
                    local_audits.extend(audits)

            groups = [[code] for code in members] if args.scheme == "single" else [members]
            predictions = []
            models = []
            def train_group(group):
                if args.scheme == "single":
                    parts, group_audits = load_parts(group[0])
                    group_parts = {group[0]: parts}
                else:
                    group_audits = []
                    group_parts = parts_by_code
                train = pl.concat([group_parts[code]["train"] for code in group])
                validation = pl.concat([group_parts[code]["validation"] for code in group])
                model, audit = fit_one(train, validation, columns, config, args.threads)
                group_id = group[0] if args.scheme == "single" else "pooled"
                model_path = window_root / "models" / f"{group_id}.json"
                model_path.parent.mkdir(parents=True, exist_ok=True)
                model.save_model(model_path)
                model_entry = {
                        "window": window_index,
                        "group_id": group_id,
                        "stocks": group,
                        "features": columns,
                        "training_rows": train.height,
                        "validation_rows": validation.height,
                        "training_audit": audit,
                        "model_path": str(model_path.relative_to(window_root)),
                        "model_hash": digest(model_path),
                    }
                group_predictions = []
                for code in group:
                    test = group_parts[code]["test"]
                    pred = model.predict(np.asarray(test.select(columns).to_numpy(), dtype=np.float32)).astype(np.float64)
                    if not np.isfinite(pred).all():
                        raise ValueError("nonfinite next-block XGBoost prediction")
                    group_predictions.append(
                        test.select(
                            "trade_date",
                            "target_trade_date",
                            "ts_code",
                            "session",
                            "time_block",
                            "target_log_rv",
                        ).with_columns(
                            pl.lit(window_index).alias("window"),
                            pl.Series("prediction_log_rv", pred),
                        )
                    )
                return model_entry, group_predictions, group_audits

            window_root.joinpath("models").mkdir(parents=True, exist_ok=True)
            if len(groups) > 1 and args.model_workers > 1:
                with ThreadPoolExecutor(max_workers=args.model_workers) as executor:
                    trained = list(executor.map(train_group, groups))
            else:
                trained = [train_group(group) for group in groups]
            for model_entry, group_predictions, group_audits in trained:
                models.append(model_entry)
                predictions.extend(group_predictions)
                local_audits.extend(group_audits)
            output = pl.concat(predictions).sort(["trade_date", "ts_code", "session", "time_block"])
            atomic_parquet(output, window_root / "predictions.parquet")
            atomic_json({"models": models}, window_root / "models.json")
            atomic_json(local_audits, window_root / "sample_audit.json")
            complete = {
                "window": window_index,
                "rows": output.height,
                "seconds": time.perf_counter() - before,
                "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "selected_trees": [model["training_audit"]["selected_trees"] for model in models],
                "output_hashes": {
                    name: digest(window_root / name)
                    for name in ("predictions.parquet", "models.json", "sample_audit.json")
                },
            }
            atomic_json(complete, complete_path)
            all_predictions.append(output)
            window_audits.append(complete)
            sample_audits.extend(local_audits)
            print(json.dumps(complete), flush=True)

    for path, expected in hashes.items():
        if digest(Path(path)) != expected:
            raise SystemExit(f"input changed during XGBoost training: {path}")
    result = pl.concat(all_predictions).sort(["trade_date", "ts_code", "session", "time_block"])
    if result.unique(["trade_date", "ts_code", "session", "time_block"]).height != result.height:
        raise ValueError("duplicate next-block XGBoost prediction keys")
    atomic_parquet(result, destination / "predictions.parquet")
    atomic_json(window_audits, destination / "window_audit.json")
    atomic_json({"zero_rv_policy": "origin-and-target", "splits": sample_audits}, destination / "sample_audit.json")
    manifest = {
        "model": "xgboost",
        "model_provenance": "paper_appendix_B_supplement_no_author_script",
        "scheme": args.scheme,
        "horizon": horizon,
        "target": "next_intraday_block_log_rv",
        "fixed_members": len(members),
        "rows": result.height,
        "windows": len(windows),
        "bounded": bounded,
        "features": len(columns),
        "seed": int(config["seed"]),
        "refit": True,
        "refit_sample": "training_plus_validation_after_tree_selection",
        "threads": args.threads,
        "model_workers": args.model_workers,
        "attempt_seconds": time.perf_counter() - started,
        "total_window_seconds": sum(row["seconds"] for row in window_audits),
        "peak_rss_bytes": max(row["peak_rss_bytes"] for row in window_audits),
        "inputs": hashes,
        "identity": identity,
    }
    atomic_json(manifest, destination / "manifest.json")
    atomic_json({"status": "complete", "identity": identity}, destination / "run.json")
    print(json.dumps({key: manifest[key] for key in ("model", "scheme", "horizon", "rows", "windows", "peak_rss_bytes")}))


if __name__ == "__main__":
    main()
