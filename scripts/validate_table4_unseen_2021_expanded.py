"""Independent inventory, metric, MCS, and pooled-linear validation for Table 4 pilot."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))

from intraday_volatility.evaluation import model_confidence_set
from intraday_volatility.io import atomic_json


ROOT = PROJECT / "artifacts/research_v3_author"
RUN = ROOT / "table4_unseen_2021_expanded_60m"
VARIANTS = ("retrospective", "causal_heldout")
MODELS = (
    "ols_unseen", "ols_universal", "ols_augmented", "lasso_universal",
    "mlp_universal", "mlp_augmented", "lstm_universal", "lstm_augmented",
)
KEYS = ["ts_code", "trade_date", "target_trade_date", "session", "time_block", "window"]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calendar_and_windows() -> tuple[list, list[tuple[int, int, int]]]:
    dates = (
        pl.read_parquet(ROOT / "reference/trading_calendar.parquet")
        .filter(pl.col("is_observed_market_day")).sort("trade_date")["trade_date"].to_list()
    )
    windows = [(20, end, min(end + 250, len(dates))) for end in range(1020, len(dates), 250)]
    return dates, windows


def test_slice(frame: pl.DataFrame, neural_window: int, dates: list, windows: list) -> pl.DataFrame:
    _, end, finish = windows[neural_window]
    condition = pl.col("sample_eligible") & (pl.col("trade_date") >= dates[end])
    if finish < len(dates):
        condition &= pl.col("trade_date") < dates[finish]
    return frame.filter(condition).sort(["trade_date", "ts_code", "session", "time_block"])


def linear_prediction_checks() -> dict:
    dates, windows = calendar_and_windows()
    max_ols_difference = 0.0
    max_lasso_difference = 0.0
    for preprocessing in VARIANTS:
        for neural_window in (2, 3, 4):
            feature_window = 2 if preprocessing == "retrospective" else neural_window
            for scheme in ("universal", "augmented"):
                feature_root = RUN / (
                    f"features/preprocessing={preprocessing}/window={feature_window}/scheme={scheme}"
                )
                frame = test_slice(
                    pl.concat([pl.read_parquet(path) for path in sorted(feature_root.glob("stock=*/rows.parquet"))]),
                    neural_window, dates, windows,
                )
                source = ROOT / (
                    f"experiments_fixed81_zero_filtered/horizon=60/model=ols/scheme={scheme}/models.json"
                )
                entry = next(
                    item for item in json.loads(source.read_text())
                    if int(item["window"]) == neural_window
                )
                prediction = np.column_stack(
                    [np.ones(frame.height), frame.select(entry["features"]).to_numpy()]
                ) @ np.asarray(entry["beta"])
                stored = pl.read_parquet(
                    RUN / f"prediction_parts/preprocessing={preprocessing}/window={neural_window}/model=ols_{scheme}.parquet"
                ).sort(KEYS)
                expected = frame.select(KEYS[:-1]).with_columns(
                    pl.lit(neural_window).alias("window"),
                    pl.Series("prediction_log_rv", prediction),
                ).select(KEYS + ["prediction_log_rv"]).sort(KEYS)
                if not expected.select(KEYS).equals(stored.select(KEYS)):
                    raise RuntimeError("independent OLS keys differ")
                max_ols_difference = max(
                    max_ols_difference,
                    float(np.max(np.abs(
                        expected["prediction_log_rv"].to_numpy()
                        - stored["prediction_log_rv"].to_numpy()
                    ))),
                )

            lasso_root = RUN / (
                f"features_lasso/preprocessing={preprocessing}/window={feature_window}"
            )
            frame = test_slice(
                pl.concat([pl.read_parquet(path) for path in sorted(lasso_root.glob("stock=*/rows.parquet"))]),
                neural_window, dates, windows,
            )
            prediction = np.full(frame.height, np.nan)
            lasso_run = ROOT / "experiments_fixed81_zero_filtered/horizon=60/model=lasso/scheme=universal"
            for lasso_window in range(19):
                fixed = pl.read_parquet(
                    lasso_run / f"window={lasso_window}/predictions.parquet", columns=["trade_date"]
                )
                mask = frame["trade_date"].is_between(
                    fixed["trade_date"].min(), fixed["trade_date"].max()
                ).to_numpy()
                if not mask.any():
                    continue
                entry = json.loads(
                    (lasso_run / f"window={lasso_window}/models.json").read_text()
                )["models"][0]
                prediction[mask] = (
                    frame.filter(pl.Series(mask)).select([f"f_{index:04}" for index in range(160)]).to_numpy()
                    @ np.asarray(entry["coef"]) + float(entry["intercept"])
                )
            if not np.isfinite(prediction).all():
                raise RuntimeError("independent LASSO cadence left unassigned rows")
            stored = pl.read_parquet(
                RUN / f"prediction_parts/preprocessing={preprocessing}/window={neural_window}/model=lasso_universal.parquet"
            ).sort(KEYS)
            expected = frame.select(KEYS[:-1]).with_columns(
                pl.lit(neural_window).alias("window"),
                pl.Series("prediction_log_rv", prediction),
            ).select(KEYS + ["prediction_log_rv"]).sort(KEYS)
            if not expected.select(KEYS).equals(stored.select(KEYS)):
                raise RuntimeError("independent LASSO keys differ")
            max_lasso_difference = max(
                max_lasso_difference,
                float(np.max(np.abs(
                    expected["prediction_log_rv"].to_numpy()
                    - stored["prediction_log_rv"].to_numpy()
                ))),
            )
    np.testing.assert_allclose(max_ols_difference, 0.0, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(max_lasso_difference, 0.0, rtol=0.0, atol=1e-12)
    return {
        "max_abs_ols_prediction_difference": max_ols_difference,
        "max_abs_lasso_prediction_difference": max_lasso_difference,
    }


def main() -> None:
    manifest = json.loads((RUN / "manifest.json").read_text())
    for raw_path, expected in manifest["inputs"].items():
        if digest(Path(raw_path)) != expected:
            raise RuntimeError(f"manifest input hash mismatch: {raw_path}")
    result = pl.read_parquet(RUN / "predictions.parquet")
    if result.height != 2 * len(MODELS) * 36979 or result.null_count().sum_horizontal().item() != 0:
        raise RuntimeError("prediction inventory differs")
    for preprocessing in VARIANTS:
        reference = None
        for model in MODELS:
            current = result.filter(
                (pl.col("preprocessing") == preprocessing) & (pl.col("model") == model)
            ).sort(KEYS)
            if current.height != 36979 or current["ts_code"].n_unique() != 16:
                raise RuntimeError("model inventory differs")
            keys = current.select(KEYS + ["target_log_rv"])
            if reference is None:
                reference = keys
            elif not reference.equals(keys):
                raise RuntimeError("common prediction keys or labels differ")

    error = result["target_log_rv"].to_numpy() - result["prediction_log_rv"].to_numpy()
    qlike = np.expm1(error) - error
    log_mse = np.square(error)
    ru = 100.0 * (0.4**2 / 2.0 * np.exp(error / 2.0) - 0.4**2 / 4.0 * np.exp(error))
    np.testing.assert_allclose(result["error"].to_numpy(), error, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(result["qlike"].to_numpy(), qlike, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(result["log_mse"].to_numpy(), log_mse, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(result["ru_percent"].to_numpy(), ru, rtol=1e-13, atol=1e-14)

    per_stock = result.group_by("preprocessing", "model", "ts_code").agg(
        pl.col("qlike", "log_mse", "ru_percent").mean()
    ).sort(["preprocessing", "model", "ts_code"])
    stored_per_stock = pl.read_csv(RUN / "per_stock.csv").sort(
        ["preprocessing", "model", "ts_code"]
    )
    for column in ("qlike", "log_mse", "ru_percent"):
        np.testing.assert_allclose(per_stock[column], stored_per_stock[column], rtol=1e-13, atol=1e-14)

    summary = per_stock.group_by("preprocessing", "model").agg(
        pl.col("qlike").mean().alias("stock_equal_qlike"),
        pl.col("log_mse").mean().alias("stock_equal_log_mse"),
        pl.col("ru_percent").mean().alias("stock_equal_ru_percent"),
        pl.len().alias("stocks"),
    ).sort(["preprocessing", "model"])
    stored_summary = pl.read_csv(RUN / "summary.csv").sort(["preprocessing", "model"])
    for column in ("stock_equal_qlike", "stock_equal_log_mse", "stock_equal_ru_percent"):
        np.testing.assert_allclose(summary[column], stored_summary[column], rtol=1e-13, atol=1e-14)

    daily = (
        result.group_by("preprocessing", "trade_date", "model", "ts_code")
        .agg(pl.col("qlike", "log_mse").mean())
        .group_by("preprocessing", "trade_date", "model")
        .agg(pl.col("qlike", "log_mse").mean())
        .sort(["preprocessing", "trade_date", "model"])
    )
    stored_daily = pl.read_parquet(RUN / "daily_losses.parquet").sort(
        ["preprocessing", "trade_date", "model"]
    )
    for column in ("qlike", "log_mse"):
        np.testing.assert_allclose(daily[column], stored_daily[column], rtol=1e-13, atol=1e-14)

    stored_mcs = json.loads((RUN / "mcs.json").read_text())
    for preprocessing in VARIANTS:
        wide = (
            daily.filter(pl.col("preprocessing") == preprocessing)
            .select("trade_date", "model", "qlike")
            .pivot(on="model", index="trade_date", values="qlike")
            .sort("trade_date")
        )
        reproduced = model_confidence_set(
            wide.select(MODELS).to_numpy(), list(MODELS),
            size=0.05, reps=5000, block_size=5, seed=42,
        )
        if reproduced["included"] != stored_mcs[preprocessing]["included"]:
            raise RuntimeError("MCS included set differs")
        for model in MODELS:
            np.testing.assert_allclose(
                reproduced["pvalues"][model], stored_mcs[preprocessing]["pvalues"][model],
                rtol=0.0, atol=0.0,
            )

    linear = linear_prediction_checks()
    validation = {
        "status": "passed",
        "prediction_rows": result.height,
        "rows_per_preprocessing_model": 36979,
        "stocks": 16,
        "models": list(MODELS),
        "checks": [
            "manifest input hashes", "common keys and labels", "loss formulas",
            "Equation 21 realized utility", "stock-equal summaries", "daily aggregation",
            "5% QLIKE MCS", "independent pooled OLS predictions",
            "independent rolling pooled LASSO predictions",
        ],
        **linear,
    }
    atomic_json(validation, RUN / "validation.json")
    print(json.dumps(validation, ensure_ascii=False))


if __name__ == "__main__":
    main()
