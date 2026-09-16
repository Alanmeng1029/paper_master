"""Train one leakage-audited fixed81 LSTM for next-day daily RV."""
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
import torch
import yaml

from intraday_volatility.fixed81_estimators import fit_paper_lstm, require_mps
from intraday_volatility.fixed81_nextday import lstm_sequence_columns, nextday_fitting_windows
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/author_v3_mlp_mps.yaml"))
    parser.add_argument(
        "--task",
        choices=["daily2daily", "intraday10m2daily", "intraday30m2daily", "intraday60m2daily"],
        required=True,
    )
    parser.add_argument("--scheme", choices=["universal", "augmented"], required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--max-windows", type=int)
    parser.add_argument("--max-stocks", type=int)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--execution-batch-size", type=int)
    parser.add_argument("--drop-sequence-positions", type=int, nargs="*", default=[])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    drop_positions = tuple(sorted(set(args.drop_sequence_positions)))
    if len(drop_positions) != len(args.drop_sequence_positions):
        raise SystemExit("drop sequence positions must be unique")
    if drop_positions and not args.task.startswith("intraday"):
        raise SystemExit("sequence-position ablation is defined only for Intraday2Daily")
    if drop_positions and args.output_root is None and not args.dry_run:
        raise SystemExit("sequence-position ablation requires --output-root")

    limits = [args.max_windows, args.max_stocks, args.max_epochs, args.execution_batch_size]
    if any(value is not None and value < 1 for value in limits):
        raise SystemExit("all execution bounds must be positive")
    bounded = any(value is not None for value in (args.max_windows, args.max_stocks, args.max_epochs))
    adapted = bounded or args.execution_batch_size is not None or bool(drop_positions)
    if adapted and args.output_root is None and not args.dry_run:
        raise SystemExit("bounded or adapted runs require --output-root")

    config = yaml.safe_load(args.config.read_text())
    locked = {
        "lstm_hidden": [128, 64],
        "neural_refit": False,
        "neural_learning_rate": 0.001,
        "patience": 10,
        "lstm_epochs": 100,
        "validation_days": 250,
        "seed": 42,
    }
    for key, expected in locked.items():
        if config.get(key) != expected:
            raise SystemExit(f"configuration differs from locked paper LSTM: {key}")
    if config.get("runtime", {}).get("device") != "mps":
        raise SystemExit("next-day LSTM production requires device: mps")
    epochs = args.max_epochs or int(config["lstm_epochs"])
    if epochs > int(config["lstm_epochs"]):
        raise SystemExit("epoch cap exceeds the frozen specification")
    batch_size = args.execution_batch_size or int(config["batch_size"])
    if batch_size < 1:
        raise SystemExit("batch size must be positive")
    device = None if args.dry_run else require_mps()
    torch.set_num_threads(int(config["runtime"]["threads"]))

    project = args.config.resolve().parent.parent
    root = project / config["artifact_root"]
    input_root = root / "nextday_fixed81" / f"task={args.task}"
    input_manifest_path = input_root / "manifest.json"
    input_validation_path = input_root / "validation.json"
    if not input_manifest_path.is_file() or not input_validation_path.is_file():
        raise SystemExit(f"validated next-day inputs are unavailable for {args.task}")
    input_manifest = json.loads(input_manifest_path.read_text())
    input_validation = json.loads(input_validation_path.read_text())
    if (input_manifest.get("identity", {}).get("target") != "next_complete_daily_log_rv"
            or input_validation.get("status") != "passed"):
        raise SystemExit("wrong or unvalidated next-day target contract")

    members_path = root / "reference/fixed_universe/members.parquet"
    members = pl.read_parquet(members_path).sort("ts_code")["ts_code"].to_list()
    if len(members) != 81 or len(set(members)) != 81:
        raise SystemExit("wrong fixed81 inventory")
    if args.max_stocks is not None:
        members = members[: args.max_stocks]
    paths = [input_root / f"stock={code}" / "rows.parquet" for code in members]
    if any(not path.is_file() for path in paths):
        raise SystemExit("next-day stock inventory is incomplete")
    frames = {code: pl.read_parquet(path).sort("trade_date") for code, path in zip(members, paths, strict=True)}
    columns, sequence_length, channels = lstm_sequence_columns(
        next(iter(frames.values())), args.scheme, drop_positions
    )
    if any(lstm_sequence_columns(frame, args.scheme, drop_positions) != (columns, sequence_length, channels)
           for frame in frames.values()):
        raise RuntimeError("next-day predictor schema differs across stocks")

    calendar_path = root / "reference/trading_calendar.parquet"
    calendar = (
        pl.read_parquet(calendar_path)
        .filter(pl.col("is_observed_market_day"))
        .sort("trade_date")["trade_date"]
        .to_list()
    )
    windows = list(nextday_fitting_windows(
        len(calendar), initial=int(config["initial_train_days"]), step=int(config["update_days"]),
        warmup=20, validation_days=int(config["validation_days"]),
    ))
    if args.max_windows is not None:
        windows = windows[: args.max_windows]
    row_counts = []
    for window_index, window in enumerate(windows):
        train_rows = sum(split(frame, calendar, window["train_start"], window["train_end"]).height for frame in frames.values())
        validation_rows = sum(split(frame, calendar, window["validation_start"], window["validation_end"]).height for frame in frames.values())
        row_counts.append({"window": window_index, "training_rows": train_rows, "validation_rows": validation_rows})
    if args.dry_run:
        print(json.dumps({
            "task": args.task, "model": "lstm", "scheme": args.scheme, "stocks": len(members),
            "windows": len(windows), "features": len(columns), "epochs": epochs,
            "execution_batch_size": batch_size, "validation_days": int(config["validation_days"]),
            "sequence_length": sequence_length, "channels": channels, "row_counts": row_counts,
            "dropped_sequence_positions": list(drop_positions),
            "device": "mps" if torch.backends.mps.is_available() else "unavailable",
        }))
        return

    source_paths = [
        args.config.resolve(), input_manifest_path, input_validation_path, members_path, calendar_path,
        Path(__file__).resolve(), project / "src/intraday_volatility/fixed81_estimators.py",
        project / "src/intraday_volatility/fixed81_nextday.py", *paths,
    ]
    hashes = {str(path): digest(path) for path in source_paths}
    identity = {
        "hashes": hashes, "task": args.task, "scheme": args.scheme, "members": members,
        "windows": windows, "epochs": epochs, "author_epochs": int(config["lstm_epochs"]),
        "execution_batch_size": batch_size, "author_batch_size": int(config["batch_size"]),
        "validation_days": int(config["validation_days"]), "features": columns,
        "sequence_length": sequence_length, "channels": channels,
        "dropped_sequence_positions": list(drop_positions),
        "seed": int(config["seed"]), "device": str(device), "cpu_fallback": False,
        "python": sys.version, "torch": str(torch.__version__), "numpy": np.__version__,
    }
    destination = args.output_root or (
        root / "experiments_fixed81_nextday" / f"task={args.task}" / "model=lstm" / f"scheme={args.scheme}"
    )
    if destination.exists():
        if not args.resume:
            raise SystemExit(f"existing run requires --resume: {destination}")
        stored = json.loads((destination / "run.json").read_text()).get("identity")
        if stored != identity:
            raise SystemExit("resume identity differs from the existing run")
    else:
        destination.mkdir(parents=True)
    atomic_json({"status": "running", "identity": identity}, destination / "run.json")

    started = time.perf_counter()
    all_predictions = []
    window_audits = []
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
        train_parts = [split(frame, calendar, window["train_start"], window["train_end"]) for frame in frames.values()]
        valid_parts = [split(frame, calendar, window["validation_start"], window["validation_end"]) for frame in frames.values()]
        train = pl.concat(train_parts)
        valid = pl.concat(valid_parts)
        train_x = train.select(columns).to_numpy()
        train_y = train["target_daily_log_rv"].to_numpy()
        valid_x = valid.select(columns).to_numpy()
        valid_y = valid["target_daily_log_rv"].to_numpy()

        def progress(row: dict) -> None:
            print(json.dumps({"window": window_index, **row}), flush=True)

        model, x_stats, y_stats, training_audit = fit_paper_lstm(
            train_x, train_y, valid_x, valid_y, seed=int(config["seed"]), epochs=epochs,
            batch_size=batch_size, patience=int(config["patience"]),
            learning_rate=float(config["neural_learning_rate"]), progress=progress,
            sequence_length=sequence_length, channels=channels,
        )
        checkpoint_root = window_root / "checkpoints" / "pooled"
        checkpoint_root.mkdir(parents=True, exist_ok=True)
        weights_path = checkpoint_root / "weights.pt"
        stats_path = checkpoint_root / "normalization.npz"
        torch.save({name: value.detach().cpu() for name, value in model.state_dict().items()}, weights_path)
        np.savez(stats_path, x_mean=x_stats.mean, x_variance=x_stats.variance,
                 y_mean=y_stats.mean, y_variance=y_stats.variance)

        predictions = []
        split_audit = []
        for code, frame in frames.items():
            test = split(frame, calendar, window["test_start"], window["test_end"])
            values = test.select(columns).to_numpy()
            batches = []
            with torch.no_grad():
                for offset in range(0, len(values), batch_size):
                    normalized = np.asarray(x_stats.transform(values[offset:offset + batch_size]), dtype=np.float32)
                    batches.append(model(torch.from_numpy(normalized).to(device)).view(-1).cpu().numpy().astype(np.float64))
            prediction = y_stats.inverse(np.concatenate(batches))
            if not np.isfinite(prediction).all():
                raise RuntimeError("nonfinite next-day LSTM prediction")
            predictions.append(
                test.select("trade_date", "target_trade_date", "ts_code", "target_daily_log_rv")
                .rename({"target_daily_log_rv": "target_log_rv"})
                .with_columns(pl.lit(window_index).alias("window"), pl.Series("prediction_log_rv", prediction))
            )
            split_audit.extend((
                {"split": "train", "ts_code": code, "eligible": train_parts[members.index(code)].height},
                {"split": "validation", "ts_code": code, "eligible": valid_parts[members.index(code)].height},
                {"split": "test", "ts_code": code, "eligible": test.height},
            ))
        output = pl.concat(predictions).sort(["trade_date", "ts_code"])
        atomic_parquet(output, window_root / "predictions.parquet")
        atomic_json({"models": [{
            "window": window_index, "stocks": members, "features": columns,
            "sequence_length": sequence_length, "channels": channels,
            "dropped_sequence_positions": list(drop_positions),
            "training_rows": train.height, "validation_rows": valid.height,
            "training_audit": training_audit,
            "checkpoint_hashes": {
                str(weights_path.relative_to(window_root)): digest(weights_path),
                str(stats_path.relative_to(window_root)): digest(stats_path),
            },
        }]}, window_root / "models.json")
        atomic_json({"window": window_index, "splits": split_audit}, window_root / "sample_audit.json")
        complete = {
            "window": window_index, "rows": output.height, "seconds": time.perf_counter() - before,
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "output_hashes": {name: digest(window_root / name) for name in
                              ["predictions.parquet", "models.json", "sample_audit.json"]},
        }
        atomic_json(complete, complete_path)
        all_predictions.append(output)
        window_audits.append(complete)
        print(json.dumps(complete), flush=True)

    for path, expected in hashes.items():
        if digest(Path(path)) != expected:
            raise SystemExit(f"input changed during training: {path}")
    result = pl.concat(all_predictions).sort(["trade_date", "ts_code"])
    if result.unique(["trade_date", "ts_code"]).height != result.height:
        raise RuntimeError("duplicate next-day prediction keys")
    atomic_parquet(result, destination / "predictions.parquet")
    atomic_json(window_audits, destination / "window_audit.json")
    manifest = {
        "model": "lstm", "model_provenance": "paper_appendix_B_supplement_no_author_script",
        "scheme": args.scheme, "task": args.task,
        "target": "next_complete_daily_log_rv", "fixed_members": len(members),
        "rows": result.height, "windows": len(windows), "bounded": bounded,
        "features": len(columns), "sequence_length": sequence_length, "channels": channels,
        "ablation": bool(drop_positions), "dropped_sequence_positions": list(drop_positions),
        "seed": int(config["seed"]), "refit": False,
        "execution_batch_size": batch_size, "author_batch_size": int(config["batch_size"]),
        "author_deviation": True,
        "ensemble_deviation": "single seed42 instead of paper ten-model ensemble",
        "nextday_embargo": "origin immediately before test start excluded from fitting",
        "device": str(device), "cpu_fallback": False,
        "attempt_seconds": time.perf_counter() - started,
        "total_window_seconds": sum(row["seconds"] for row in window_audits),
        "peak_rss_bytes": max(row["peak_rss_bytes"] for row in window_audits),
        "inputs": hashes, "identity": identity,
    }
    atomic_json(manifest, destination / "manifest.json")
    atomic_json({"status": "complete", "identity": identity}, destination / "run.json")
    print(json.dumps({key: manifest[key] for key in
                      ["task", "model", "scheme", "rows", "windows", "peak_rss_bytes"]}), flush=True)


if __name__ == "__main__":
    main()
