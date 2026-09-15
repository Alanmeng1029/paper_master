"""Run the paper's daily ARIMA(1,1,1), labelled SARIMA for table parity."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import yaml
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from intraday_volatility.fixed81_nextday import nextday_fitting_windows
from intraday_volatility.io import atomic_json, atomic_parquet


parser = argparse.ArgumentParser()
parser.add_argument("--config", type=Path, default=Path("configs/author_v3.yaml"))
parser.add_argument("--output-root", type=Path)
parser.add_argument("--max-windows", type=int)
parser.add_argument("--max-stocks", type=int)
args = parser.parse_args()
started = time.perf_counter()
config = yaml.safe_load(args.config.read_text())
project = args.config.resolve().parent.parent
root = project / config["artifact_root"]
input_root = root / "nextday_fixed81/task=daily2daily"
if json.loads((input_root / "validation.json").read_text()).get("status") != "passed":
    raise SystemExit("validated Daily2Daily target contract unavailable")
daily_root = root / "observations_fixed81_daily"
members = pl.read_parquet(root / "reference/fixed_universe/members.parquet").sort("ts_code")["ts_code"].to_list()
if args.max_stocks is not None:
    if args.max_stocks < 1:
        raise SystemExit("--max-stocks must be positive")
    members = members[:args.max_stocks]
if args.max_windows is not None and args.max_windows < 1:
    raise SystemExit("--max-windows must be positive")
if (args.max_stocks is not None or args.max_windows is not None) and args.output_root is None:
    raise SystemExit("bounded runs require --output-root")
destination = args.output_root or root / "experiments_fixed81_nextday/task=daily2daily/model=sarima/scheme=single"
if destination.exists():
    raise SystemExit(f"refusing to overwrite existing run: {destination}")
calendar = pl.read_parquet(root / "reference/trading_calendar.parquet").filter(pl.col("is_observed_market_day")).sort("trade_date")["trade_date"].to_list()
windows = list(nextday_fitting_windows(len(calendar), initial=int(config["initial_train_days"]),
                                       step=int(config["update_days"]), warmup=20))
if args.max_windows is not None:
    windows = windows[:args.max_windows]
predictions, models, audit = [], [], []
input_paths = [args.config, input_root / "manifest.json", input_root / "validation.json", Path(__file__)]
for code in members:
    daily_path = daily_root / f"stock={code}" / "observations.parquet"
    rows_path = input_root / f"stock={code}" / "rows.parquet"
    daily = pl.read_parquet(daily_path).sort("trade_date")
    rows = pl.read_parquet(rows_path).sort("trade_date")
    values = daily["daily_log_rv"].to_numpy()
    if len(values) != len(calendar) or not np.array_equal(daily["trade_date"].to_numpy(), np.asarray(calendar)):
        raise RuntimeError(f"daily ARIMA calendar differs for {code}")
    eligible_by_origin = dict(zip(rows["trade_date"].to_list(), rows["sample_eligible"].to_list(), strict=True))
    target_by_origin = dict(zip(rows["trade_date"].to_list(), rows["target_daily_log_rv"].to_list(), strict=True))
    for window_index, window in enumerate(windows):
        # Training origins [train_start, train_end) have labels observed through
        # daily index train_end, so the level series includes that endpoint.
        train_values = values[window["train_start"]:window["train_end"] + 1]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            fitted = ARIMA(train_values, order=(1, 1, 1), trend=None).fit()
        converged = bool(fitted.mle_retvals.get("converged", True))
        models.append({"window": window_index, "ts_code": code, "order": [1, 1, 1],
                       "params": fitted.params.tolist(), "param_names": list(fitted.param_names),
                       "converged": converged})
        state = fitted
        stock_predictions = []
        for origin in range(window["test_start"], window["test_end"]):
            # Current-day RV is known at the close forecast origin.
            state = state.extend([values[origin]])
            forecast = float(state.forecast(1)[0])
            origin_date = calendar[origin]
            if eligible_by_origin[origin_date]:
                stock_predictions.append({"trade_date": origin_date, "target_trade_date": calendar[origin + 1],
                                          "ts_code": code, "target_log_rv": target_by_origin[origin_date],
                                          "window": window_index, "prediction_log_rv": forecast})
        predictions.append(pl.DataFrame(stock_predictions))
        audit.append({"window": window_index, "ts_code": code, "train_levels": len(train_values),
                      "test_origins": window["test_end"] - window["test_start"],
                      "eligible_predictions": len(stock_predictions), "converged": converged,
                      "convergence_warnings": sum(issubclass(item.category, ConvergenceWarning) for item in caught)})
    input_paths.extend([daily_path, rows_path])
result = pl.concat(predictions).sort(["trade_date", "ts_code"])
if result.is_empty() or not result["prediction_log_rv"].is_finite().all() or result.unique(["trade_date", "ts_code"]).height != result.height:
    raise RuntimeError("invalid daily ARIMA predictions")
destination.mkdir(parents=True, exist_ok=False)
atomic_parquet(result, destination / "predictions.parquet")
atomic_json({"model": "sarima", "actual_daily_model": "ARIMA(1,1,1)", "scheme": "single",
             "task": "daily2daily", "target": "next_complete_daily_log_rv", "fixed_members": len(members),
             "rows": result.height, "windows": len(windows), "bounded": args.max_stocks is not None or args.max_windows is not None,
             "state_update": "fixed window parameters; append each observed origin daily RV; one-step forecast",
             "provenance": "paper_section_5_1_1_supplement_no_author_script", "seconds": time.perf_counter() - started,
             "inputs": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in input_paths}},
            destination / "manifest.json")
atomic_json({"windows": windows, "fits": audit}, destination / "sample_audit.json")
atomic_json({"models": models}, destination / "models.json")
print(json.dumps({"task": "daily2daily", "model": "sarima", "actual": "ARIMA(1,1,1)",
                  "scheme": "single", "rows": result.height, "stocks": len(members), "windows": len(windows),
                  "converged": sum(item["converged"] for item in audit), "fits": len(audit),
                  "seconds": time.perf_counter() - started}))
