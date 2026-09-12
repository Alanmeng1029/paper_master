"""Reproducible annual out-of-sample runners for research_v2."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from .config import Settings
from .io import atomic_parquet, write_manifest
from .io import atomic_json, file_fingerprint
from .evaluation import add_losses, stock_equal_summary
import json

HAR = ["log_rv", "own_daily_lag_1", "own_daily_lag_5", "own_daily_lag_21", "target_slot_seasonality_21"]
FULL = ["log_rv"] + [f"own_slot_lag_{i}" for i in range(1, 22)] + ["own_daily_lag_1", "own_daily_lag_5", "own_daily_lag_21"]
EXPERIMENT_DIR = "experiments_corrected"


@dataclass(frozen=True)
class Window:
    test_year: int
    train_end: int
    validation_year: int


def window(test_year: int) -> Window:
    if test_year not in (2022, 2023, 2024, 2025, 2026):
        raise ValueError("test_year must be 2022..2026")
    return Window(test_year, test_year - 2, test_year - 1)


def _valid(frame: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
    return frame.filter(pl.all_horizontal([pl.col(x).is_not_null() & pl.col(x).is_finite() for x in columns + ["target_log_rv"]]))


def _new_model(name: str, alpha: float | None, seed: int):
    if name in ("har", "ols"):
        return LinearRegression()
    if name == "lasso":
        return Pipeline([("scale", StandardScaler()), ("model", Lasso(alpha=alpha or 1e-3, max_iter=20_000, random_state=seed))])
    if name == "xgboost":
        return XGBRegressor(n_estimators=2000, max_depth=10, learning_rate=.1, tree_method="hist", early_stopping_rounds=10, random_state=seed, n_jobs=4, objective="reg:squarederror")
    if name == "mlp":
        return Pipeline([("scale", StandardScaler()), ("model", MLPRegressor(hidden_layer_sizes=(128, 64, 32), activation="relu", solver="adam", learning_rate_init=.001, batch_size=1024, max_iter=100, early_stopping=True, n_iter_no_change=10, random_state=seed))])
    raise ValueError("LSTM needs the optional neural environment and is intentionally not silently substituted")


def _fit_predict(name: str, features: list[str], train: pl.DataFrame, valid: pl.DataFrame, test: pl.DataFrame, seed: int) -> tuple[np.ndarray, dict[str, float | int]]:
    audit: dict[str, float | int] = {}
    if name == "lasso":
        candidates = np.geomspace(1e-6, 1, 13)
        scores = []
        for alpha in candidates:
            candidate = _new_model(name, float(alpha), seed)
            candidate.fit(train.select(features).to_numpy(), train["target_log_rv"].to_numpy())
            scores.append(mean_squared_error(valid["target_log_rv"], candidate.predict(valid.select(features).to_numpy())))
        selected = float(candidates[int(np.argmin(scores))])
        audit["selected_alpha"] = selected
        model = _new_model(name, selected, seed)
    else:
        model = _new_model(name, None, seed)
        if name == "xgboost":
            model.fit(train.select(features).to_numpy(), train["target_log_rv"].to_numpy(), eval_set=[(valid.select(features).to_numpy(), valid["target_log_rv"].to_numpy())], verbose=False)
            trees = getattr(model, "best_iteration", None)
            selected = trees + 1 if trees is not None else 2000
            audit["selected_trees"] = int(selected)
            model = XGBRegressor(n_estimators=selected, max_depth=10, learning_rate=.1, tree_method="hist", random_state=seed, n_jobs=4, objective="reg:squarederror")
    combined = pl.concat([train, valid])
    model.fit(combined.select(features).to_numpy(), combined["target_log_rv"].to_numpy())
    return model.predict(test.select(features).to_numpy()), audit


def run_experiment(settings: Settings, *, pool: str, horizon: int, model: str, scheme: str, test_year: int,
                   feature_source: str | None = None) -> dict[str, int]:
    if model in ("mlp", "lstm"):
        raise ValueError("Neural models now use the chronological research_v3 runner; see 生产执行计划.md")
    if scheme not in ("single", "universal", "augmented"):
        raise ValueError("scheme must be single, universal, or augmented")
    if model in ("mlp", "lstm") and scheme == "single":
        raise ValueError("MLP/LSTM Single is outside the preregistered design")
    source = Path(feature_source) if feature_source else settings.research_v2 / "features_rust" / f"pool={pool}" / f"horizon={horizon}" / "features.parquet"
    if not source.exists():
        raise FileNotFoundError(f"features absent: {source}")
    frame = pl.read_parquet(source).filter(pl.col("market_coverage") >= .8)
    variables = HAR if model == "har" else FULL
    if scheme == "augmented": variables = variables + ["market_loo_current"]
    # Fix the row universe, not only the stock universe, before any scheme fit.
    frame = _valid(frame, sorted(set(HAR + FULL + ["market_loo_current"])))
    w = window(test_year)
    train = frame.filter(pl.col("trade_date").dt.year() <= w.train_end)
    valid = frame.filter(pl.col("trade_date").dt.year() == w.validation_year)
    test = frame.filter(pl.col("trade_date").dt.year() == w.test_year)
    if not min(train.height, valid.height, test.height): raise ValueError("empty chronological split")
    # Freeze the common evaluation universe before fitting any scheme.  This
    # prevents a pooled method from looking better merely because it predicts
    # easier names for which a Single model lacks sufficient history.
    min_rows = max(252, 2 * (len(variables) + 1))
    eligible = (train.group_by("ts_code").len().filter(pl.col("len") >= min_rows)
                .join(valid.group_by("ts_code").agg(pl.col("trade_date").n_unique().alias("valid_days")), on="ts_code")
                .filter(pl.col("valid_days") >= 20).select("ts_code"))
    test = test.join(eligible, on="ts_code", how="inner")
    keys = ["trade_date", "ts_code", "session", "time_block", "origin_minute_index", "target_end_minute_index"]
    records: list[pl.DataFrame] = []
    root = settings.research_v2 / EXPERIMENT_DIR / f"pool={pool}" / f"horizon={horizon}" / f"model={model}" / f"scheme={scheme}" / f"test_year={test_year}"
    identity = {"revision": "common_rows_stock_equal_v1", "variables": variables, "seed": settings.random_seed,
                "input_fingerprint": file_fingerprint([source, Path(__file__)]), "test_year": test_year,
                "model": model, "scheme": scheme}
    run_path = root / "run_identity.json"
    if run_path.exists() and json.loads(run_path.read_text()) != identity:
        raise ValueError("Checkpoint identity changed; use a new output version")
    atomic_json(identity, run_path)
    stock_audits = {}
    if scheme == "single":
        checkpoints = root / "single_checkpoints"
        for code in test["ts_code"].unique().to_list():
            checkpoint = checkpoints / f"{code.replace('.', '_')}.parquet"
            audit_path = checkpoint.with_suffix(".json")
            if checkpoint.exists() and audit_path.exists():
                records.append(pl.read_parquet(checkpoint))
                stock_audits[code] = json.loads(audit_path.read_text())
                continue
            a, b, c = (x.filter(pl.col("ts_code") == code) for x in (train, valid, test))
            if a.height < min_rows or b["trade_date"].n_unique() < 20: continue
            values, stock_audits[code] = _fit_predict(model, variables, a, b, c, settings.random_seed)
            record = c.select(keys + ["target_log_rv"]).with_columns(pl.Series("prediction_log_rv", values, dtype=pl.Float64))
            atomic_parquet(record, checkpoint)
            atomic_json(stock_audits[code], audit_path)
            records.append(record)
    else:
        values, fit_audit = _fit_predict(model, variables, train, valid, test, settings.random_seed)
        records.append(test.select(keys + ["target_log_rv"]).with_columns(pl.Series("prediction_log_rv", values, dtype=pl.Float64)))
    if not records: raise ValueError("no eligible test rows")
    prediction = add_losses(pl.concat(records).with_columns(pl.lit(pool).alias("pool"), pl.lit(horizon).cast(pl.Int16).alias("horizon_minutes"), pl.lit(model).alias("model"), pl.lit(scheme).alias("scheme"), pl.lit(test_year).cast(pl.Int16).alias("test_year"), pl.lit(settings.random_seed).cast(pl.Int32).alias("seed")))
    atomic_parquet(prediction, root / "predictions.parquet")
    summary = stock_equal_summary(prediction)
    atomic_parquet(summary, root / "summary.parquet")
    write_manifest(root, asset="research_v2_corrected_experiment", config={"variables": variables, "seed": settings.random_seed, "train_end": w.train_end, "validation_year": w.validation_year, "test_year": test_year, "feature_source": str(source), "fit_audit": fit_audit if scheme != "single" else stock_audits, "aggregation": "equal_stock", "warning": "legacy_features_require_v3_rebuild"}, inputs=[source], rows=prediction.height)
    return {"predictions": prediction.height, "symbols": prediction["ts_code"].n_unique()}


def summarize_experiments(settings: Settings) -> dict[str, int]:
    files = sorted((settings.research_v2 / EXPERIMENT_DIR).glob("pool=*/horizon=*/model=*/scheme=*/test_year=*/predictions.parquet"))
    if not files: raise FileNotFoundError("no experiment predictions")
    summary = stock_equal_summary(pl.scan_parquet(files)).collect()
    root = settings.research_v2 / "reports_corrected"; root.mkdir(parents=True, exist_ok=True)
    atomic_parquet(summary, root / "experiment_summary.parquet"); summary.write_csv(root / "experiment_summary.csv")
    return {"experiments": summary.height, "prediction_rows": int(summary["n"].sum())}
