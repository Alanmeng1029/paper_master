"""Run the paper-text intraday SARIMA Single baseline on the fixed81 panel.

The paper fixes ARIMA(1,1,1), sets the seasonal period to the number of
intraday buckets, and says all other seasonal parameters are zero.  This is
therefore SARIMA(1,1,1)x(0,0,0,s), a deliberately literal specification whose
seasonal period does not alter the likelihood or forecasts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import resource
import time
import warnings

import numpy as np
import polars as pl
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX
import yaml

from intraday_volatility.fixed81_contract import fitting_windows
from intraday_volatility.io import atomic_json, atomic_parquet


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/author_v3.yaml"))
    parser.add_argument("--horizon", type=int, choices=[10, 30, 60], required=True)
    parser.add_argument("--max-windows", type=int)
    parser.add_argument("--max-stocks", type=int)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.max_windows is not None and args.max_windows < 1:
        raise SystemExit("--max-windows must be positive")
    if args.max_stocks is not None and args.max_stocks < 1:
        raise SystemExit("--max-stocks must be positive")
    bounded = args.max_windows is not None or args.max_stocks is not None
    if bounded and args.output_root is None and not args.dry_run:
        raise SystemExit("bounded runs require --output-root")

    config = yaml.safe_load(args.config.read_text())
    project = args.config.resolve().parent.parent
    root = project / config["artifact_root"]
    horizon = args.horizon
    bins = 240 // horizon
    observation_root = root / config["fixed_observation_directory"] / f"horizon={horizon}"
    observation_manifest_path = observation_root / "manifest.json"
    observation_manifest = json.loads(observation_manifest_path.read_text())
    if (
        observation_manifest.get("asset") != "author_v3_fixed81_observations"
        or observation_manifest.get("config", {}).get("horizon_minutes") != horizon
        or observation_manifest.get("config", {}).get("zero_flag")
        != "author_ffill_rv_equals_zero_before_clip_v1"
    ):
        raise SystemExit("wrong fixed81 observation contract")
    if config.get("zero_rv_policy") != "origin-and-target":
        raise SystemExit("intraday SARIMA requires origin-and-target zero mask")

    members_path = root / "reference/fixed_universe/members.parquet"
    members = pl.read_parquet(members_path).sort("ts_code")["ts_code"].to_list()
    if len(members) != 81 or len(set(members)) != 81:
        raise SystemExit("wrong fixed81 inventory")
    if args.max_stocks:
        members = members[: args.max_stocks]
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
    if args.dry_run:
        print(json.dumps({"model": "sarima", "horizon": horizon, "seasonal_period": bins,
                          "seasonal_order": [0, 0, 0, bins], "stocks": len(members), "windows": len(windows)}))
        return

    destination = args.output_root or root / "experiments_fixed81" / "model=sarima" / "scheme=single" / f"horizon={horizon}"
    if destination.exists():
        raise SystemExit(f"refusing to overwrite existing run: {destination}")
    observation_paths = [observation_root / f"stock={code}" / "observations.parquet" for code in members]
    sources = [args.config.resolve(), Path(__file__).resolve(), members_path, calendar_path,
               observation_manifest_path, *observation_paths]
    started = time.perf_counter()
    predictions: list[pl.DataFrame] = []
    models = []
    audits = []
    expected_rows = len(calendar) * bins
    for code, path in zip(members, observation_paths, strict=True):
        frame = pl.read_parquet(path).sort(["trade_date", "slot"])
        if frame.height != expected_rows or frame["ts_code"].unique().to_list() != [code]:
            raise RuntimeError(f"invalid observation grid for {code}")
        if not np.array_equal(frame["slot"].to_numpy(), np.tile(np.arange(bins), len(calendar))):
            raise RuntimeError(f"invalid slot ordering for {code}")
        values = frame["log_rv"].to_numpy()
        zeros = frame["rv_zero_before_clip"].to_numpy()
        if not np.isfinite(values).all():
            raise RuntimeError(f"nonfinite observation for {code}")
        for window_index, (start, end, finish) in enumerate(windows):
            first = start * bins
            first_origin = end * bins
            stop = min(finish * bins, len(values) - 1)
            training = values[first:first_origin + 1]
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                fitted = SARIMAX(training, order=(1, 1, 1), seasonal_order=(0, 0, 0, bins), trend=None).fit(disp=False)
            converged = bool(fitted.mle_retvals.get("converged", True))
            full = values[first:stop + 1]
            restored = SARIMAX(full, order=(1, 1, 1), seasonal_order=(0, 0, 0, bins), trend=None).filter(fitted.params)
            target_local = np.arange(first_origin + 1 - first, stop + 1 - first)
            forecasts = np.asarray(restored.predict(start=int(target_local[0]), end=int(target_local[-1]), dynamic=False))
            origins = np.arange(first_origin, stop)
            keep = ~(zeros[origins] | zeros[origins + 1])
            origins = origins[keep]
            forecasts = forecasts[keep]
            origin_rows = frame[origins]
            target_rows = frame[origins + 1]
            predictions.append(origin_rows.select("trade_date", "ts_code", "session", "time_block").with_columns(
                pl.Series("target_trade_date", target_rows["trade_date"]),
                pl.Series("target_log_rv", target_rows["log_rv"]),
                pl.lit(window_index).alias("window"),
                pl.Series("prediction_log_rv", forecasts),
            ))
            models.append({"window": window_index, "ts_code": code, "order": [1, 1, 1],
                           "seasonal_order": [0, 0, 0, bins], "params": fitted.params.tolist(),
                           "param_names": list(fitted.param_names), "converged": converged})
            audits.append({"window": window_index, "ts_code": code, "train_levels": len(training),
                           "test_origins": stop - first_origin, "eligible_predictions": int(keep.sum()),
                           "converged": converged,
                           "convergence_warnings": sum(issubclass(item.category, ConvergenceWarning) for item in caught)})
    result = pl.concat(predictions).sort(["trade_date", "ts_code", "session", "time_block"])
    keys = ["trade_date", "ts_code", "session", "time_block"]
    if result.is_empty() or result.unique(keys).height != result.height or not result["prediction_log_rv"].is_finite().all():
        raise RuntimeError("invalid intraday SARIMA predictions")
    destination.mkdir(parents=True, exist_ok=False)
    atomic_parquet(result, destination / "predictions.parquet")
    atomic_json({"models": models}, destination / "models.json")
    atomic_json({"windows": windows, "fits": audits}, destination / "sample_audit.json")
    manifest = {"model": "sarima", "actual_intraday_model": f"SARIMA(1,1,1)x(0,0,0,{bins})",
                "seasonal_effect": "degenerate_zero_seasonal_order", "scheme": "single", "horizon": horizon,
                "task": "next_intraday_block", "target": "next_intraday_block_log_rv", "fixed_members": len(members),
                "rows": result.height, "windows": len(windows), "bounded": bounded,
                "state_update": "fixed window parameters; one-step Kalman predictions conditioned on observed levels",
                "provenance": "paper_section_5_1_1_text_literal_supplement_no_author_script",
                "seconds": time.perf_counter() - started, "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "inputs": {str(path): digest(path) for path in sources}}
    atomic_json(manifest, destination / "manifest.json")
    print(json.dumps({key: manifest[key] for key in ("model", "horizon", "rows", "windows", "seconds", "peak_rss_bytes")}))


if __name__ == "__main__":
    main()
