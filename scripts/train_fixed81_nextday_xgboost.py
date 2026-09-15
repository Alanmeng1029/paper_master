"""Train one leakage-audited fixed81 XGBoost for next-day daily RV."""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb
import yaml

from intraday_volatility.fixed81_nextday import nextday_fitting_windows, predictor_columns
from intraday_volatility.io import atomic_json, atomic_parquet


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split(frame: pl.DataFrame, calendar: list, left: int, right: int) -> pl.DataFrame:
    selected = frame.filter(
        (pl.col("trade_date") >= calendar[left]) & (pl.col("trade_date") < calendar[right])
    )
    if selected.height != right - left:
        raise RuntimeError("incomplete next-day origin grid")
    selected = selected.filter("sample_eligible")
    if selected.is_empty():
        raise RuntimeError("zero daily-RV filter removed an entire split")
    return selected


def new_model(config: dict, *, estimators: int, early_stopping: bool, threads: int) -> xgb.XGBRegressor:
    kwargs = dict(
        n_estimators=estimators,
        max_depth=int(config["xgb_max_depth"]),
        learning_rate=float(config["xgb_learning_rate"]),
        tree_method="hist",
        random_state=int(config["seed"]),
        n_jobs=threads,
        objective="reg:squarederror",
    )
    if early_stopping:
        kwargs["early_stopping_rounds"] = int(config["patience"])
    return xgb.XGBRegressor(**kwargs)


def fit_one(train: pl.DataFrame, valid: pl.DataFrame, columns: list[str], config: dict,
            threads: int) -> tuple[xgb.XGBRegressor, dict]:
    train_x = np.asarray(train.select(columns).to_numpy(), dtype=np.float32)
    train_y = np.asarray(train["target_daily_log_rv"].to_numpy(), dtype=np.float32)
    valid_x = np.asarray(valid.select(columns).to_numpy(), dtype=np.float32)
    valid_y = np.asarray(valid["target_daily_log_rv"].to_numpy(), dtype=np.float32)
    selection = new_model(config, estimators=int(config["xgb_estimators"]),
                          early_stopping=True, threads=threads)
    selection.fit(train_x, train_y, eval_set=[(valid_x, valid_y)], verbose=False)
    selected_trees = int(selection.best_iteration) + 1
    history = [float(value) for value in selection.evals_result()["validation_0"]["rmse"]]
    if selected_trees < 1 or selected_trees > int(config["xgb_estimators"]):
        raise RuntimeError("invalid selected XGBoost tree count")
    combined_x = np.concatenate((train_x, valid_x), axis=0)
    combined_y = np.concatenate((train_y, valid_y), axis=0)
    final = new_model(config, estimators=selected_trees, early_stopping=False, threads=threads)
    final.fit(combined_x, combined_y, verbose=False)
    return final, {
        "selected_trees": selected_trees,
        "best_iteration_zero_based": int(selection.best_iteration),
        "best_validation_rmse": history[int(selection.best_iteration)],
        "selection_rounds_run": len(history),
        "validation_rmse_by_round": history,
        "refit_rows": int(combined_x.shape[0]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/author_v3.yaml"))
    parser.add_argument("--task", choices=["daily2daily", "intraday10m2daily", "intraday30m2daily", "intraday60m2daily"], required=True)
    parser.add_argument("--scheme", choices=["single", "universal", "augmented"], required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--max-windows", type=int)
    parser.add_argument("--max-stocks", type=int)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if any(value is not None and value < 1 for value in (args.max_windows, args.max_stocks, args.threads)):
        raise SystemExit("execution bounds and thread count must be positive")
    bounded = args.max_windows is not None or args.max_stocks is not None
    if bounded and args.output_root is None and not args.dry_run:
        raise SystemExit("bounded runs require --output-root")

    config = yaml.safe_load(args.config.read_text())
    locked = {"xgb_learning_rate": 0.1, "xgb_max_depth": 10, "xgb_estimators": 2000,
              "patience": 10, "validation_days": 250, "seed": 42}
    for key, expected in locked.items():
        if config.get(key) != expected:
            raise SystemExit(f"configuration differs from locked appendix-B XGBoost: {key}")
    threads = args.threads or int(config["runtime"]["threads"])
    project = args.config.resolve().parent.parent
    root = project / config["artifact_root"]
    input_root = root / "nextday_fixed81" / f"task={args.task}"
    input_manifest_path = input_root / "manifest.json"
    input_validation_path = input_root / "validation.json"
    if not input_manifest_path.is_file() or not input_validation_path.is_file():
        raise SystemExit(f"validated next-day inputs are unavailable for {args.task}")
    input_manifest = json.loads(input_manifest_path.read_text())
    if (input_manifest.get("identity", {}).get("target") != "next_complete_daily_log_rv"
            or json.loads(input_validation_path.read_text()).get("status") != "passed"):
        raise SystemExit("wrong or unvalidated next-day target contract")

    members_path = root / "reference/fixed_universe/members.parquet"
    members = pl.read_parquet(members_path).sort("ts_code")["ts_code"].to_list()
    if len(members) != 81 or len(set(members)) != 81:
        raise SystemExit("wrong fixed81 inventory")
    if args.max_stocks is not None:
        members = members[:args.max_stocks]
    paths = [input_root / f"stock={code}" / "rows.parquet" for code in members]
    if any(not path.is_file() for path in paths):
        raise SystemExit("next-day stock inventory is incomplete")
    frames = {code: pl.read_parquet(path).sort("trade_date") for code, path in zip(members, paths, strict=True)}
    columns = predictor_columns(next(iter(frames.values())), args.scheme)
    if any(predictor_columns(frame, args.scheme) != columns for frame in frames.values()):
        raise RuntimeError("next-day predictor schema differs across stocks")
    calendar_path = root / "reference/trading_calendar.parquet"
    calendar = (pl.read_parquet(calendar_path).filter(pl.col("is_observed_market_day"))
                .sort("trade_date")["trade_date"].to_list())
    windows = list(nextday_fitting_windows(
        len(calendar), initial=int(config["initial_train_days"]), step=int(config["update_days"]),
        warmup=20, validation_days=int(config["validation_days"])))
    if args.max_windows is not None:
        windows = windows[:args.max_windows]
    row_counts = []
    for index, window in enumerate(windows):
        row_counts.append({
            "window": index,
            "training_rows": sum(split(frame, calendar, window["train_start"], window["train_end"]).height for frame in frames.values()),
            "validation_rows": sum(split(frame, calendar, window["validation_start"], window["validation_end"]).height for frame in frames.values()),
        })
    if args.dry_run:
        print(json.dumps({"task": args.task, "scheme": args.scheme, "stocks": len(members),
                          "windows": len(windows), "features": len(columns), "threads": threads,
                          "row_counts": row_counts}))
        return

    source_paths = [args.config.resolve(), input_manifest_path, input_validation_path, members_path,
                    calendar_path, Path(__file__).resolve(),
                    project / "src/intraday_volatility/fixed81_nextday.py", *paths]
    hashes = {str(path): digest(path) for path in source_paths}
    identity = {"hashes": hashes, "task": args.task, "scheme": args.scheme, "members": members,
                "windows": windows, "features": columns, "threads": threads, "seed": int(config["seed"]),
                "learning_rate": float(config["xgb_learning_rate"]), "max_depth": int(config["xgb_max_depth"]),
                "max_estimators": int(config["xgb_estimators"]), "early_stopping_rounds": int(config["patience"]),
                "validation_days": int(config["validation_days"]), "xgboost": xgb.__version__,
                "numpy": np.__version__, "python": sys.version}
    destination = args.output_root or (root / "experiments_fixed81_nextday" / f"task={args.task}"
                                       / "model=xgboost" / f"scheme={args.scheme}")
    if destination.exists():
        if not args.resume:
            raise SystemExit(f"existing run requires --resume: {destination}")
        if json.loads((destination / "run.json").read_text()).get("identity") != identity:
            raise SystemExit("resume identity differs from the existing run")
    else:
        destination.mkdir(parents=True)
    atomic_json({"status": "running", "identity": identity}, destination / "run.json")

    started = time.perf_counter()
    all_predictions, window_audits = [], []
    for window_index, window in enumerate(windows):
        window_root = destination / f"window={window_index}"
        complete_path = window_root / "complete.json"
        if complete_path.is_file():
            complete = json.loads(complete_path.read_text())
            for name, expected in complete["output_hashes"].items():
                if digest(window_root / name) != expected:
                    raise SystemExit(f"corrupt resumed window output: {name}")
            all_predictions.append(pl.read_parquet(window_root / "predictions.parquet"))
            window_audits.append(complete)
            print(json.dumps({"window": window_index, "status": "reused_verified"}), flush=True)
            continue
        before = time.perf_counter()
        predictions, models, split_audit = [], [], []
        if args.scheme in ("universal", "augmented"):
            train_parts = [split(frame, calendar, window["train_start"], window["train_end"]) for frame in frames.values()]
            valid_parts = [split(frame, calendar, window["validation_start"], window["validation_end"]) for frame in frames.values()]
            train, valid = pl.concat(train_parts), pl.concat(valid_parts)
            model, training_audit = fit_one(train, valid, columns, config, threads)
            model_path = window_root / "models" / "pooled.json"
            model_path.parent.mkdir(parents=True, exist_ok=True)
            model.save_model(model_path)
            models.append({"window": window_index, "ts_code": None, "stocks": members, "features": columns,
                           "training_rows": train.height, "validation_rows": valid.height,
                           "training_audit": training_audit,
                           "model_path": str(model_path.relative_to(window_root)), "model_hash": digest(model_path)})
            for code, frame in frames.items():
                test = split(frame, calendar, window["test_start"], window["test_end"])
                values = np.asarray(test.select(columns).to_numpy(), dtype=np.float32)
                pred = model.predict(values).astype(np.float64)
                predictions.append(test.select("trade_date", "target_trade_date", "ts_code", "target_daily_log_rv")
                    .rename({"target_daily_log_rv": "target_log_rv"})
                    .with_columns(pl.lit(window_index).alias("window"), pl.Series("prediction_log_rv", pred)))
                split_audit.extend(({"split": "train", "ts_code": code, "eligible": train_parts[members.index(code)].height},
                                    {"split": "validation", "ts_code": code, "eligible": valid_parts[members.index(code)].height},
                                    {"split": "test", "ts_code": code, "eligible": test.height}))
        else:
            for code, frame in frames.items():
                train = split(frame, calendar, window["train_start"], window["train_end"])
                valid = split(frame, calendar, window["validation_start"], window["validation_end"])
                test = split(frame, calendar, window["test_start"], window["test_end"])
                model, training_audit = fit_one(train, valid, columns, config, threads)
                model_path = window_root / "models" / f"{code}.json"
                model_path.parent.mkdir(parents=True, exist_ok=True)
                model.save_model(model_path)
                models.append({"window": window_index, "ts_code": code, "stocks": [code], "features": columns,
                               "training_rows": train.height, "validation_rows": valid.height,
                               "training_audit": training_audit,
                               "model_path": str(model_path.relative_to(window_root)), "model_hash": digest(model_path)})
                pred = model.predict(np.asarray(test.select(columns).to_numpy(), dtype=np.float32)).astype(np.float64)
                predictions.append(test.select("trade_date", "target_trade_date", "ts_code", "target_daily_log_rv")
                    .rename({"target_daily_log_rv": "target_log_rv"})
                    .with_columns(pl.lit(window_index).alias("window"), pl.Series("prediction_log_rv", pred)))
                split_audit.extend(({"split": "train", "ts_code": code, "eligible": train.height},
                                    {"split": "validation", "ts_code": code, "eligible": valid.height},
                                    {"split": "test", "ts_code": code, "eligible": test.height}))
        output = pl.concat(predictions).sort(["trade_date", "ts_code"])
        if not output["prediction_log_rv"].is_finite().all():
            raise RuntimeError("nonfinite next-day XGBoost prediction")
        atomic_parquet(output, window_root / "predictions.parquet")
        atomic_json({"models": models}, window_root / "models.json")
        atomic_json({"window": window_index, "splits": split_audit}, window_root / "sample_audit.json")
        complete = {"window": window_index, "rows": output.height, "seconds": time.perf_counter() - before,
                    "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "selected_trees": [m["training_audit"]["selected_trees"] for m in models],
                    "output_hashes": {name: digest(window_root / name) for name in
                                      ["predictions.parquet", "models.json", "sample_audit.json"]}}
        atomic_json(complete, complete_path)
        all_predictions.append(output); window_audits.append(complete)
        print(json.dumps(complete), flush=True)

    for path, expected in hashes.items():
        if digest(Path(path)) != expected:
            raise SystemExit(f"input changed during training: {path}")
    result = pl.concat(all_predictions).sort(["trade_date", "ts_code"])
    if result.unique(["trade_date", "ts_code"]).height != result.height:
        raise RuntimeError("duplicate next-day prediction keys")
    atomic_parquet(result, destination / "predictions.parquet")
    atomic_json(window_audits, destination / "window_audit.json")
    manifest = {"model": "xgboost", "model_provenance": "paper_appendix_B_supplement",
                "scheme": args.scheme, "task": args.task, "target": "next_complete_daily_log_rv",
                "fixed_members": len(members), "rows": result.height, "windows": len(windows),
                "bounded": bounded, "features": len(columns), "seed": int(config["seed"]),
                "refit": True, "refit_sample": "training_plus_validation_after_tree_selection",
                "nextday_embargo": "origin immediately before test start excluded from fitting",
                "threads": threads, "attempt_seconds": time.perf_counter() - started,
                "total_window_seconds": sum(row["seconds"] for row in window_audits),
                "peak_rss_bytes": max(row["peak_rss_bytes"] for row in window_audits),
                "inputs": hashes, "identity": identity}
    atomic_json(manifest, destination / "manifest.json")
    atomic_json({"status": "complete", "identity": identity}, destination / "run.json")
    print(json.dumps({key: manifest[key] for key in
                      ["task", "model", "scheme", "rows", "windows", "peak_rss_bytes"]}), flush=True)


if __name__ == "__main__":
    main()
