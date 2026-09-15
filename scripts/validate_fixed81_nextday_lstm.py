"""Independently restore and validate a fixed81 next-day LSTM run."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
import yaml

from intraday_volatility.evaluation import add_losses
from intraday_volatility.fixed81_estimators import paper_lstm
from intraday_volatility.fixed81_nextday import nextday_fitting_windows
from intraday_volatility.io import atomic_json


def split(frame: pl.DataFrame, calendar: list, left: int, right: int) -> pl.DataFrame:
    selected = frame.filter(
        (pl.col("trade_date") >= calendar[left]) & (pl.col("trade_date") < calendar[right])
    )
    if selected.height != right - left:
        raise SystemExit("independent split has an incomplete origin grid")
    return selected.filter("sample_eligible")


def sequence_columns(frame: pl.DataFrame, scheme: str) -> tuple[list[str], int, int]:
    own = sorted(column for column in frame.columns if column.startswith("own_"))
    market = sorted(column for column in frame.columns if column.startswith("market_"))
    if not own or len(own) != len(market):
        raise ValueError("next-day LSTM channels are incomplete")
    if scheme == "universal":
        return own, len(own), 1
    return [column for pair in zip(own, market, strict=True) for column in pair], len(own), 2


parser = argparse.ArgumentParser()
parser.add_argument("run", type=Path)
parser.add_argument("--config", type=Path, default=Path("configs/author_v3_mlp_mps.yaml"))
args = parser.parse_args()

manifest = json.loads((args.run / "manifest.json").read_text())
if (manifest.get("model") != "lstm" or manifest.get("target") != "next_complete_daily_log_rv"
        or manifest.get("model_provenance") != "paper_appendix_B_supplement_no_author_script"):
    raise SystemExit("not a next-day LSTM run")
for name, expected in manifest.get("inputs", {}).items():
    path = Path(name)
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise SystemExit(f"training input identity changed: {name}")

config = yaml.safe_load(args.config.read_text())
project = args.config.resolve().parent.parent
root = project / config["artifact_root"]
input_root = root / "nextday_fixed81" / f"task={manifest['task']}"
if json.loads((input_root / "validation.json").read_text()).get("status") != "passed":
    raise SystemExit("canonical next-day inputs are no longer validated")
members = (
    pl.read_parquet(root / "reference/fixed_universe/members.parquet")
    .sort("ts_code")["ts_code"].to_list()[: int(manifest["fixed_members"])]
)
frames = {code: pl.read_parquet(input_root / f"stock={code}" / "rows.parquet").sort("trade_date")
          for code in members}
columns, sequence_length, channels = sequence_columns(next(iter(frames.values())), manifest["scheme"])
calendar = (
    pl.read_parquet(root / "reference/trading_calendar.parquet")
    .filter(pl.col("is_observed_market_day")).sort("trade_date")["trade_date"].to_list()
)
windows = list(nextday_fitting_windows(
    len(calendar), initial=int(config["initial_train_days"]), step=int(config["update_days"]),
    warmup=20, validation_days=int(config["validation_days"]),
))[: int(manifest["windows"])]
prediction = pl.read_parquet(args.run / "predictions.parquet")
if prediction.is_empty() or prediction.unique(["trade_date", "ts_code"]).height != prediction.height:
    raise SystemExit("missing or duplicate prediction keys")

expected_rows = []
max_prediction_difference = 0.0
max_mean_difference = 0.0
max_variance_difference = 0.0
for window_index, window in enumerate(windows):
    window_root = args.run / f"window={window_index}"
    model_entry = json.loads((window_root / "models.json").read_text())["models"][0]
    if (model_entry["features"] != columns or model_entry["stocks"] != members
            or model_entry["sequence_length"] != sequence_length or model_entry["channels"] != channels
            or manifest["sequence_length"] != sequence_length or manifest["channels"] != channels):
        raise SystemExit("stored feature order or stock pool differs from canonical input")
    checkpoints = model_entry["checkpoint_hashes"]
    for name, expected in checkpoints.items():
        if hashlib.sha256((window_root / name).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"checkpoint hash mismatch: {name}")
    weights_path = next(window_root / name for name in checkpoints if name.endswith("weights.pt"))
    stats_path = next(window_root / name for name in checkpoints if name.endswith("normalization.npz"))
    stats = np.load(stats_path)
    train = pl.concat([split(frame, calendar, window["train_start"], window["train_end"])
                       for frame in frames.values()])
    valid = pl.concat([split(frame, calendar, window["validation_start"], window["validation_end"])
                       for frame in frames.values()])
    train_x = train.select(columns).to_numpy()
    train_y = train["target_daily_log_rv"].to_numpy()
    independent = {
        "x_mean": train_x.mean(axis=0), "x_variance": train_x.var(axis=0),
        "y_mean": train_y.mean(), "y_variance": train_y.var(),
    }
    for name, value in independent.items():
        difference = float(np.max(np.abs(stats[name] - value)))
        if "mean" in name:
            max_mean_difference = max(max_mean_difference, difference)
        else:
            max_variance_difference = max(max_variance_difference, difference)
        np.testing.assert_allclose(stats[name], value, rtol=1e-11, atol=1e-12)
    if model_entry["training_rows"] != train.height or model_entry["validation_rows"] != valid.height:
        raise SystemExit("stored neural split sizes differ from canonical inputs")
    history = model_entry["training_audit"]["epochs"]
    best = min(history, key=lambda row: row["validation_mse_standardized"])
    if model_entry["training_audit"]["best_epoch"] != best["epoch"]:
        raise SystemExit("stored checkpoint is not identified with the best validation epoch")
    if not model_entry["training_audit"]["device"].startswith("mps") or model_entry["training_audit"]["cpu_fallback"]:
        raise SystemExit("training audit does not prove MPS-only fitting")

    model = paper_lstm(sequence_length, channels)
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    model.eval()
    for code, frame in frames.items():
        test = split(frame, calendar, window["test_start"], window["test_end"])
        normalized = ((test.select(columns).to_numpy() - stats["x_mean"])
                      / np.sqrt(stats["x_variance"])).astype(np.float32)
        with torch.no_grad():
            scaled = model(torch.from_numpy(normalized)).view(-1).numpy().astype(np.float64)
        restored = scaled * np.sqrt(stats["y_variance"]) + stats["y_mean"]
        observed = prediction.filter(
            (pl.col("window") == window_index) & (pl.col("ts_code") == code)
        ).sort("trade_date")
        difference = float(np.max(np.abs(restored - observed["prediction_log_rv"].to_numpy())))
        max_prediction_difference = max(max_prediction_difference, difference)
        np.testing.assert_allclose(restored, observed["prediction_log_rv"].to_numpy(), rtol=1e-6, atol=1e-6)
        expected_rows.append(
            test.select("trade_date", "target_trade_date", "ts_code", "target_daily_log_rv")
            .rename({"target_daily_log_rv": "target_log_rv"})
            .with_columns(pl.lit(window_index).alias("window"))
        )

expected = pl.concat(expected_rows).sort(["trade_date", "ts_code"])
actual = prediction.select(expected.columns).sort(["trade_date", "ts_code"])
if not actual.equals(expected):
    raise SystemExit("prediction keys, labels, daily zero mask, or next-day boundary differ")
losses = add_losses(prediction).group_by("ts_code").agg(pl.col("qlike", "log_mse").mean())
report = {
    "status": "passed", "model": "lstm", "task": manifest["task"], "scheme": manifest["scheme"],
    "rows": prediction.height, "stocks": len(members), "windows": len(windows),
    "bounded": bool(manifest.get("bounded")),
    "stock_equal_qlike": float(losses["qlike"].mean()),
    "stock_equal_log_mse": float(losses["log_mse"].mean()),
    "max_prediction_difference": max_prediction_difference,
    "max_mean_difference": max_mean_difference, "max_variance_difference": max_variance_difference,
    "checks": ["input hashes", "unique keys", "canonical labels", "daily zero mask", "next-day embargo",
               "independent training normalization", "best epoch", "restored checkpoint predictions", "MPS-only fitting"],
}
atomic_json(report, args.run / "validation.json")
print(json.dumps(report))
