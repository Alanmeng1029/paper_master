"""Explain completed 60-minute Intraday2Daily models without retraining.

Figure 9 uses mean absolute local derivatives on a deterministic OOS sample.
Figure 10 uses partial-dependence curves for the latest own 60-minute RV at
three quantiles of the matching market RV. Checkpoints are loaded on CPU only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import polars as pl
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch

from generate_fixed81_commonality import svg_line_chart, write_csv
from intraday_volatility.fixed81_estimators import author_mlp, paper_lstm
from intraday_volatility.io import atomic_json


MODELS = ("ols", "mlp", "lstm")
OWN_LATEST = "own_i2d_22"
MARKET_LATEST = "market_i2d_22"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def feature_label(name: str) -> tuple[str, int, str]:
    channel = "own" if name.startswith("own_") else "market"
    position = int(name.rsplit("_", 1)[1])
    if position < 19:
        label = f"prior_day_t-{19-position}"
    else:
        label = ("open_60m", "late_morning_60m", "early_afternoon_60m", "close_60m")[position - 19]
    return channel, position, label


def load_input_rows(root: Path) -> pl.DataFrame:
    paths = sorted((root / "nextday_fixed81/task=intraday60m2daily").glob("stock=*/rows.parquet"))
    if len(paths) != 81:
        raise ValueError(f"expected 81 next-day input files, found {len(paths)}")
    return pl.concat(pl.read_parquet(path) for path in paths).filter("sample_eligible")


def oos_by_window(root: Path, inputs: pl.DataFrame) -> dict[int, pl.DataFrame]:
    predictions = pl.read_parquet(
        root / "experiments_fixed81_nextday/task=intraday60m2daily/model=mlp/scheme=augmented/predictions.parquet"
    )
    keys = ["trade_date", "target_trade_date", "ts_code"]
    joined = predictions.select(keys + ["window"]).join(inputs, on=keys, how="inner", validate="1:1")
    if joined.height != predictions.height:
        raise ValueError(f"input/OOS key mismatch: {joined.height} != {predictions.height}")
    return {int(window[0] if isinstance(window, tuple) else window): frame
            for window, frame in joined.partition_by("window", as_dict=True).items()}


def model_metadata(run_root: Path, window: int) -> tuple[list[str], dict]:
    path = run_root / f"window={window}/models.json"
    model = json.loads(path.read_text())["models"][0]
    return model["features"], model


def load_neural(run_root: Path, model_name: str, window: int, metadata: dict):
    checkpoint = run_root / f"window={window}/checkpoints/pooled"
    stats = np.load(checkpoint / "normalization.npz")
    if model_name == "mlp":
        model = author_mlp(len(metadata["features"]))
    else:
        model = paper_lstm(int(metadata["sequence_length"]), int(metadata["channels"]))
    state = torch.load(checkpoint / "weights.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, {name: stats[name] for name in stats.files}


def sample_values(frame: pl.DataFrame, features: list[str], window: int, cap: int) -> np.ndarray:
    values = frame.select(features).to_numpy()
    if len(values) <= cap:
        return values
    rng = np.random.default_rng(9100 + window)
    return values[np.sort(rng.choice(len(values), cap, replace=False))]


def neural_sensitivity(model, values: np.ndarray, stats: dict, batch_size: int = 512) -> np.ndarray:
    normalized = (values - stats["x_mean"]) / np.sqrt(stats["x_variance"])
    total = np.zeros(values.shape[1], dtype=np.float64)
    count = 0
    for start in range(0, len(normalized), batch_size):
        x = torch.tensor(normalized[start:start + batch_size], dtype=torch.float32, requires_grad=True)
        output = model(x).view(-1)
        gradient = torch.autograd.grad(output.sum(), x)[0]
        total += gradient.detach().abs().double().sum(dim=0).numpy() * float(np.sqrt(stats["y_variance"]))
        count += len(x)
    return total / count


def neural_curve(model, stats: dict, features: list[str], values: np.ndarray,
                 own_quantiles: np.ndarray, market_quantile: float) -> np.ndarray:
    own = features.index(OWN_LATEST)
    market = features.index(MARKET_LATEST)
    base = np.asarray(stats["x_mean"], dtype=np.float64).copy()
    matrix = np.repeat(base[None, :], len(own_quantiles), axis=0)
    matrix[:, own] = np.quantile(values[:, own], own_quantiles)
    matrix[:, market] = np.quantile(values[:, market], market_quantile)
    normalized = (matrix - stats["x_mean"]) / np.sqrt(stats["x_variance"])
    with torch.no_grad():
        prediction = model(torch.tensor(normalized, dtype=torch.float32)).view(-1).numpy()
    return prediction * float(np.sqrt(stats["y_variance"])) + float(stats["y_mean"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("artifacts/research_v3_author"))
    parser.add_argument("--output", type=Path,
                        default=Path("artifacts/research_v3_author/reports_current/figures9_10"))
    parser.add_argument("--gradient-sample-per-window", type=int, default=4096)
    args = parser.parse_args()
    if args.gradient_sample_per_window < 1:
        raise ValueError("gradient sample cap must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    inputs = load_input_rows(args.root)
    windows = oos_by_window(args.root, inputs)
    fingerprints: dict[str, str] = {}
    sensitivity: list[dict] = []
    curves: list[dict] = []
    interactions: list[dict] = []
    own_grid = np.linspace(.05, .95, 19)
    market_levels = (.10, .50, .90)

    # OLS is included in Figure 9 as the additive benchmark. Standardizing its
    # coefficients by OOS feature SD makes one unit a one-SD input movement.
    ols_root = args.root / "experiments_fixed81_nextday/task=intraday60m2daily/model=ols/scheme=augmented"
    ols_models_path = ols_root / "models.json"
    fingerprints[str(ols_models_path)] = digest(ols_models_path)
    ols_models = {int(model["window"]): model for model in json.loads(ols_models_path.read_text())["models"]}
    for window, frame in sorted(windows.items()):
        record = ols_models[window]
        features = record["features"]
        beta = np.asarray(record["beta"][1:], dtype=float)
        full_values = frame.select(features).to_numpy()
        reference_stats_path = (args.root /
            f"experiments_fixed81_nextday/task=intraday60m2daily/model=mlp/scheme=augmented/window={window}/checkpoints/pooled/normalization.npz")
        reference_stats = np.load(reference_stats_path)
        scaled = np.abs(beta * np.sqrt(reference_stats["x_variance"]))
        for feature, value in zip(features, scaled, strict=True):
            channel, position, label = feature_label(feature)
            sensitivity.append({"model": "ols", "window": window, "feature": feature,
                                "channel": channel, "position": position, "time_label": label,
                                "absolute_sensitivity": float(value)})
        own = features.index(OWN_LATEST)
        market = features.index(MARKET_LATEST)
        window_curves: dict[float, np.ndarray] = {}
        for market_level in market_levels:
            matrix = np.repeat(reference_stats["x_mean"][None, :], len(own_grid), axis=0)
            matrix[:, own] = np.quantile(full_values[:, own], own_grid)
            matrix[:, market] = np.quantile(full_values[:, market], market_level)
            prediction = float(record["beta"][0]) + matrix @ beta
            window_curves[market_level] = prediction
            for own_level, value in zip(own_grid, prediction, strict=True):
                curves.append({"model": "ols", "window": window,
                               "own_close_rv_quantile": float(own_level),
                               "market_close_rv_quantile": market_level,
                               "prediction_log_rv": float(value)})
        did = ((window_curves[.90][-2] - window_curves[.90][1])
               - (window_curves[.10][-2] - window_curves[.10][1]))
        target_sd = float(np.sqrt(reference_stats["y_variance"]))
        interactions.append({"model": "ols", "window": window,
                             "difference_in_differences_log_rv": float(did),
                             "absolute_did_over_training_target_sd": float(abs(did) / target_sd)})
        fingerprints[str(reference_stats_path)] = digest(reference_stats_path)

    for model_name in ("mlp", "lstm"):
        run_root = args.root / f"experiments_fixed81_nextday/task=intraday60m2daily/model={model_name}/scheme=augmented"
        for window, frame in sorted(windows.items()):
            features, metadata = model_metadata(run_root, window)
            model, stats = load_neural(run_root, model_name, window, metadata)
            values = sample_values(frame, features, window, args.gradient_sample_per_window)
            local = neural_sensitivity(model, values, stats)
            for feature, value in zip(features, local, strict=True):
                channel, position, label = feature_label(feature)
                sensitivity.append({"model": model_name, "window": window, "feature": feature,
                                    "channel": channel, "position": position, "time_label": label,
                                    "absolute_sensitivity": float(value)})
            full_values = frame.select(features).to_numpy()
            window_curves: dict[float, np.ndarray] = {}
            for market_level in market_levels:
                prediction = neural_curve(model, stats, features, full_values, own_grid, market_level)
                window_curves[market_level] = prediction
                for own_level, value in zip(own_grid, prediction, strict=True):
                    curves.append({"model": model_name, "window": window,
                                   "own_close_rv_quantile": float(own_level),
                                   "market_close_rv_quantile": market_level,
                                   "prediction_log_rv": float(value)})
            did = ((window_curves[.90][-2] - window_curves[.90][1])
                   - (window_curves[.10][-2] - window_curves[.10][1]))
            prediction_sd = float(np.sqrt(stats["y_variance"]))
            interactions.append({"model": model_name, "window": window,
                                 "difference_in_differences_log_rv": float(did),
                                 "absolute_did_over_training_target_sd": float(abs(did) / prediction_sd)})
            for path in (run_root / f"window={window}/models.json",
                         run_root / f"window={window}/checkpoints/pooled/weights.pt",
                         run_root / f"window={window}/checkpoints/pooled/normalization.npz"):
                fingerprints[str(path)] = digest(path)

    # Average first across windows, then normalize each model to unit total.
    summary_frame = (pl.DataFrame(sensitivity).group_by(["model", "channel", "position", "time_label"])
                     .agg(pl.col("absolute_sensitivity").mean()).sort(["model", "channel", "position"])
                     .with_columns((pl.col("absolute_sensitivity") /
                                   pl.col("absolute_sensitivity").sum().over("model")).alias("normalized_importance")))
    sensitivity_summary = summary_frame.to_dicts()
    curve_summary = (pl.DataFrame(curves)
                     .group_by(["model", "own_close_rv_quantile", "market_close_rv_quantile"])
                     .agg(pl.col("prediction_log_rv").mean()).sort(["model", "market_close_rv_quantile", "own_close_rv_quantile"])
                     .to_dicts())
    interaction_summary = (pl.DataFrame(interactions).group_by("model").agg(
        pl.col("difference_in_differences_log_rv").mean(),
        pl.col("difference_in_differences_log_rv").std().alias("did_std_across_windows"),
        pl.col("absolute_did_over_training_target_sd").mean(),
    ).sort("model").to_dicts())
    write_csv(args.output / "figure_9_local_sensitivity_by_window.csv", sensitivity)
    write_csv(args.output / "figure_9_importance_summary.csv", sensitivity_summary)
    write_csv(args.output / "figure_10_partial_dependence_by_window.csv", curves)
    write_csv(args.output / "figure_10_partial_dependence_summary.csv", curve_summary)
    write_csv(args.output / "figure_10_interaction_summary.csv", interaction_summary)

    series9 = {}
    for model_name in MODELS:
        for channel in ("own", "market"):
            rows = [row for row in sensitivity_summary if row["model"] == model_name and row["channel"] == channel]
            series9[f"{model_name.upper()} {channel}"] = [(row["position"], row["normalized_importance"]) for row in rows]
    svg_line_chart(args.output / "figure_9_model_sensitivity.svg",
                   "Intraday2Daily feature sensitivity: existing augmented models", series9,
                   "input position (0-18 prior days; 19 open; 22 close)", "normalized absolute sensitivity")
    series10 = {}
    for model_name in MODELS:
        for market_level in market_levels:
            rows = [row for row in curve_summary if row["model"] == model_name
                    and row["market_close_rv_quantile"] == market_level]
            series10[f"{model_name.upper()} market q{int(market_level*100)}"] = [
                (row["own_close_rv_quantile"] * 100, row["prediction_log_rv"]) for row in rows
            ]
    svg_line_chart(args.output / "figure_10_own_market_interaction.svg",
                   "Own-market close-RV interaction: existing augmented models", series10,
                   "own close 60m RV percentile", "predicted next-day log RV")
    atomic_json({
        "asset": "fixed81_figures9_10_existing_models", "training": "none; checkpoint inference and gradients only",
        "task": "intraday60m2daily", "scheme": "augmented", "windows": sorted(windows),
        "gradient_sample_per_window": args.gradient_sample_per_window,
        "figure9": "mean absolute local derivative on deterministic OOS samples; one-SD input scale; unit-sum per model",
        "figure10": "partial dependence at training-mean background; latest own/market 60m RV empirical quantiles",
        "interaction_metric": "q90-vs-q10 market difference in q90-vs-q10 own effect, scaled by training target SD",
        "inputs": fingerprints, "script_hash": digest(Path(__file__)),
    }, args.output / "manifest.json")
    importance = pl.DataFrame(sensitivity_summary)
    channel_totals = {
        (row["model"], row["channel"]): row["normalized_importance"]
        for row in importance.group_by(["model", "channel"]).agg(pl.col("normalized_importance").sum()).to_dicts()
    }
    intraday_totals = {
        row["model"]: row["normalized_importance"]
        for row in importance.filter(pl.col("position") >= 19).group_by("model")
        .agg(pl.col("normalized_importance").sum()).to_dicts()
    }
    interaction_values = {row["model"]: row["absolute_did_over_training_target_sd"]
                          for row in interaction_summary}
    (args.output / "REPORT.md").write_text(
        "# Figures 9 and 10 from completed models\n\n"
        "No model was retrained. Figure 9 loads the five completed 60-minute Intraday2Daily Augmented "
        "checkpoints and measures mean absolute local sensitivity on deterministic OOS samples; OLS is "
        "the additive benchmark. Figure 10 varies the closing own-stock 60-minute RV while holding all "
        "other inputs at each window's training mean, conditional on the matching market RV at its 10th, "
        "50th, or 90th percentile. The difference-in-differences summary quantifies non-parallelism; zero "
        "means no measured own-market interaction on this slice.\n\n"
        "## Result\n\n"
        f"LSTM assigns {channel_totals[('lstm', 'own')]:.1%} of normalized sensitivity to the own-stock "
        f"channel and {intraday_totals['lstm']:.1%} to the four current-day intraday slots. MLP assigns "
        f"{channel_totals[('mlp', 'market')]:.1%} to the market channel. The absolute interaction metric "
        f"is {interaction_values['lstm']:.2%} of a target standard deviation for LSTM and "
        f"{interaction_values['mlp']:.2%} for MLP, versus {interaction_values['ols']:.2%} for additive "
        "OLS. This supports concentrated use of recent intraday information, but not a strong and stable "
        "own-by-market interaction explanation.\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(args.output), "windows": sorted(windows),
                      "sensitivity_rows": len(sensitivity), "curve_rows": len(curves),
                      "interaction_summary": interaction_summary}))


if __name__ == "__main__":
    main()
