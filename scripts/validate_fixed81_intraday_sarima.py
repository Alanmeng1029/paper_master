"""Independently refit and restore the fixed81 intraday SARIMA supplement."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import polars as pl
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX
import yaml

from intraday_volatility.evaluation import add_losses
from intraday_volatility.io import atomic_json


# Statsmodels' optimizer can return parameters that differ by a few ulps across
# otherwise identical refits.  Keep this check substantially tighter than the
# precision needed to reproduce forecasts, while avoiding false failures from
# harmless solver-level floating-point jitter.
PARAM_RTOL = 1e-3
PARAM_ATOL = 1e-4
PREDICTION_RTOL = 1e-12
PREDICTION_ATOL = 1e-12


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


parser = argparse.ArgumentParser()
parser.add_argument("run", type=Path)
parser.add_argument("--config", type=Path, default=Path("configs/author_v3.yaml"))
parser.add_argument("--allow-bounded", action="store_true")
args = parser.parse_args()
manifest = json.loads((args.run / "manifest.json").read_text())
if (manifest.get("model") != "sarima" or manifest.get("target") != "next_intraday_block_log_rv"
        or manifest.get("seasonal_effect") != "degenerate_zero_seasonal_order"):
    raise SystemExit("not the literal paper-text intraday SARIMA supplement")
if manifest.get("bounded") and not args.allow_bounded:
    raise SystemExit("bounded trial requires --allow-bounded")
for raw_path, expected in manifest["inputs"].items():
    if digest(Path(raw_path)) != expected:
        raise SystemExit(f"input hash changed: {raw_path}")

config = yaml.safe_load(args.config.read_text())
project = args.config.resolve().parent.parent
root = project / config["artifact_root"]
horizon = int(manifest["horizon"])
bins = 240 // horizon
observation_root = root / config["fixed_observation_directory"] / f"horizon={horizon}"
members = pl.read_parquet(root / "reference/fixed_universe/members.parquet").sort("ts_code")["ts_code"].to_list()[:manifest["fixed_members"]]
windows = json.loads((args.run / "sample_audit.json").read_text())["windows"]
stored_models = json.loads((args.run / "models.json").read_text())["models"]
lookup = {(row["window"], row["ts_code"]): row for row in stored_models}
prediction = pl.read_parquet(args.run / "predictions.parquet")
keys = ["trade_date", "ts_code", "session", "time_block"]
if prediction.unique(keys).height != prediction.height or not prediction["prediction_log_rv"].is_finite().all():
    raise SystemExit("invalid stored predictions")
expected_parts = []
max_param_difference = 0.0
max_prediction_difference = 0.0
converged = 0
for code in members:
    frame = pl.read_parquet(observation_root / f"stock={code}" / "observations.parquet").sort(["trade_date", "slot"])
    values = frame["log_rv"].to_numpy()
    zeros = frame["rv_zero_before_clip"].to_numpy()
    for window_index, raw_window in enumerate(windows):
        start, end, finish = (int(value) for value in raw_window)
        first = start * bins
        first_origin = end * bins
        stop = min(finish * bins, len(values) - 1)
        training = values[first:first_origin + 1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            refit = SARIMAX(training, order=(1, 1, 1), seasonal_order=(0, 0, 0, bins), trend=None).fit(disp=False)
        converged += int(bool(refit.mle_retvals.get("converged", True)))
        stored = lookup[(window_index, code)]
        stored_params = np.asarray(stored["params"])
        difference = float(np.max(np.abs(refit.params - stored_params)))
        max_param_difference = max(max_param_difference, difference)
        np.testing.assert_allclose(
            refit.params,
            stored_params,
            rtol=PARAM_RTOL,
            atol=PARAM_ATOL,
        )
        full = values[first:stop + 1]
        restored = SARIMAX(full, order=(1, 1, 1), seasonal_order=(0, 0, 0, bins), trend=None).filter(stored_params)
        target_local = np.arange(first_origin + 1 - first, stop + 1 - first)
        forecasts = np.asarray(restored.predict(start=int(target_local[0]), end=int(target_local[-1]), dynamic=False))
        origins = np.arange(first_origin, stop)
        keep = ~(zeros[origins] | zeros[origins + 1])
        origins = origins[keep]
        forecasts = forecasts[keep]
        origin_rows = frame[origins]
        target_rows = frame[origins + 1]
        expected = origin_rows.select("trade_date", "ts_code", "session", "time_block").with_columns(
            pl.Series("target_trade_date", target_rows["trade_date"]),
            pl.Series("target_log_rv", target_rows["log_rv"]),
            pl.lit(window_index).alias("window"), pl.Series("prediction_log_rv", forecasts))
        observed = prediction.filter((pl.col("window") == window_index) & (pl.col("ts_code") == code)).sort(keys)
        expected = expected.sort(keys)
        difference = float(np.max(np.abs(observed["prediction_log_rv"].to_numpy() - expected["prediction_log_rv"].to_numpy())))
        max_prediction_difference = max(max_prediction_difference, difference)
        audit_columns = [column for column in expected.columns if column != "prediction_log_rv"]
        if not observed.select(audit_columns).equals(expected.select(audit_columns)):
            raise SystemExit("restored keys, labels, or mask differ")
        np.testing.assert_allclose(
            observed["prediction_log_rv"].to_numpy(),
            expected["prediction_log_rv"].to_numpy(),
            rtol=PREDICTION_RTOL,
            atol=PREDICTION_ATOL,
        )
        expected_parts.append(expected)
if pl.concat(expected_parts).height != prediction.height:
    raise SystemExit("prediction inventory differs")
losses = add_losses(prediction).group_by("ts_code").agg(pl.col("qlike", "log_mse").mean())
report = {"status": "passed", "model": "sarima", "scheme": "single", "horizon": horizon,
          "actual_intraday_model": manifest["actual_intraday_model"], "seasonal_effect": manifest["seasonal_effect"],
          "rows": prediction.height, "stocks": len(members), "windows": len(windows), "bounded": bool(manifest["bounded"]),
          "refit_converged": converged, "fits": len(members) * len(windows),
          "max_param_difference": max_param_difference, "max_prediction_difference": max_prediction_difference,
          "param_rtol": PARAM_RTOL, "param_atol": PARAM_ATOL,
          "prediction_rtol": PREDICTION_RTOL, "prediction_atol": PREDICTION_ATOL,
          "stock_equal_qlike": float(losses["qlike"].mean()), "stock_equal_log_mse": float(losses["log_mse"].mean()),
          "checks": ["input hashes", "independent SARIMA refit", "stored-parameter Kalman filtering",
                     "canonical labels and origin-and-target zero mask", "restored predictions"]}
atomic_json(report, args.run / "validation.json")
print(json.dumps(report))
