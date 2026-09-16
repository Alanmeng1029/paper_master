"""Expanded 60-minute Table 4 transfer test on 16 stocks listed in 2021.

The pooled MLP/LSTM checkpoints stay frozen.  Results are produced under both
the paper-compatible retrospective clipping convention and a robustness
variant whose held-out-stock clipping bounds use only history before each test
window.  The fixed81 market proxy is deliberately kept unchanged because it is
part of the feature distribution seen by the frozen augmented checkpoints.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import polars as pl

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))

from intraday_volatility.author_protocol import author_transform
from intraday_volatility.evaluation import block_bootstrap_ci, dm_test, model_confidence_set
from intraday_volatility.io import atomic_json, atomic_parquet

import pilot_table4_unseen_2021 as pilot


ROOT = PROJECT / "artifacts/research_v3_author"
OUTPUT = ROOT / "table4_unseen_2021_expanded_60m"
MARKET = ROOT / "observations_fixed81_zero_flags/horizon=60/market_observations.parquet"
FEATURE_BINARY = PROJECT / "rust/target/release/intraday-vol-features-v3-rust"
OBSERVATION_BINARY = PROJECT / "rust/target/release/intraday-vol-observations-v3-rust"
SCHEMES = ("universal", "augmented")
VARIANTS = ("retrospective", "causal_heldout")
MODELS = (
    "ols_unseen", "ols_universal", "ols_augmented", "lasso_universal",
    "mlp_universal", "mlp_augmented", "lstm_universal", "lstm_augmented",
)


def isolated_neural_prediction(
    frame: pl.DataFrame, model_name: str, scheme: str, window: int
) -> pl.DataFrame:
    width = 160 if scheme == "augmented" else 80
    columns = [f"f_{index:04}" for index in range(width)]
    with tempfile.TemporaryDirectory(prefix="table4_infer_", dir=OUTPUT) as temporary:
        temporary_root = Path(temporary)
        input_path = temporary_root / "features.npy"
        output_path = temporary_root / "predictions.npy"
        np.save(input_path, frame.select(columns).to_numpy())
        subprocess.run(
            [
                sys.executable,
                str(PROJECT / "scripts/infer_table4_checkpoint.py"),
                "--input", str(input_path),
                "--output", str(output_path),
                "--model", model_name,
                "--scheme", scheme,
                "--window", str(window),
            ],
            check=True,
            env={
                **os.environ,
                "KMP_DUPLICATE_LIB_OK": "TRUE",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "TABLE4_TORCH_THREADS": "1",
            },
        )
        prediction = np.load(output_path)
    return frame.select(pilot.KEYS[:-1] + ["target_log_rv"]).with_columns(
        pl.lit(window).alias("window"),
        pl.Series("prediction_log_rv", prediction),
        pl.lit(f"{model_name}_{scheme}").alias("model"),
    ).select(pilot.KEYS + ["target_log_rv", "prediction_log_rv", "model"])


def pooled_ols_prediction(frame: pl.DataFrame, scheme: str, window: int) -> pl.DataFrame:
    model_path = ROOT / (
        f"experiments_fixed81_zero_filtered/horizon=60/model=ols/scheme={scheme}/models.json"
    )
    entries = json.loads(model_path.read_text())
    entry = next(item for item in entries if int(item["window"]) == window)
    columns = entry["features"]
    expected_width = 160 if scheme == "augmented" else 80
    if columns != [f"f_{index:04}" for index in range(expected_width)]:
        raise RuntimeError(f"unexpected OLS feature order: {model_path}")
    beta = np.asarray(entry["beta"], dtype=float)
    values = frame.select(columns).to_numpy()
    prediction = np.column_stack([np.ones(frame.height), values]) @ beta
    return frame.select(pilot.KEYS[:-1] + ["target_log_rv"]).with_columns(
        pl.lit(window).alias("window"),
        pl.Series("prediction_log_rv", prediction),
        pl.lit(f"ols_{scheme}").alias("model"),
    ).select(pilot.KEYS + ["target_log_rv", "prediction_log_rv", "model"])


def pooled_lasso_prediction(frame: pl.DataFrame, neural_window: int) -> pl.DataFrame:
    run = ROOT / "experiments_fixed81_zero_filtered/horizon=60/model=lasso/scheme=universal"
    columns = [f"f_{index:04}" for index in range(160)]
    records = []
    assigned = 0
    for lasso_window in range(19):
        fixed_predictions = pl.read_parquet(
            run / f"window={lasso_window}/predictions.parquet", columns=["trade_date"]
        )
        left = fixed_predictions["trade_date"].min()
        right = fixed_predictions["trade_date"].max()
        current = frame.filter(pl.col("trade_date").is_between(left, right))
        if current.is_empty():
            continue
        entry = json.loads((run / f"window={lasso_window}/models.json").read_text())["models"][0]
        coefficient = np.asarray(entry["coef"], dtype=float)
        if coefficient.shape != (160,):
            raise RuntimeError(f"unexpected LASSO coefficient width in window {lasso_window}")
        prediction = current.select(columns).to_numpy() @ coefficient + float(entry["intercept"])
        records.append(
            current.select(pilot.KEYS[:-1] + ["target_log_rv"]).with_columns(
                pl.lit(neural_window).alias("window"),
                pl.Series("prediction_log_rv", prediction),
                pl.lit("lasso_universal").alias("model"),
            ).select(pilot.KEYS + ["target_log_rv", "prediction_log_rv", "model"])
        )
        assigned += current.height
    if assigned != frame.height:
        raise RuntimeError(f"LASSO cadence assigned {assigned}/{frame.height} unseen rows")
    return pl.concat(records).sort(pilot.KEYS)


def calendar_dates() -> list:
    return (
        pl.read_parquet(ROOT / "reference/trading_calendar.parquet")
        .filter(pl.col("is_observed_market_day"))
        .sort("trade_date")["trade_date"]
        .to_list()
    )


def build_retrospective_observations(selected: pl.DataFrame) -> Path:
    root = OUTPUT / "observations/preprocessing=retrospective/horizon=60"
    if (root / "market_observations.parquet").exists():
        return root
    if root.exists():
        raise RuntimeError(f"partial retrospective observation root exists: {root}")
    members = OUTPUT / "members.parquet"
    atomic_parquet(selected.select("ts_code"), members)
    subprocess.run(
        [
            str(OBSERVATION_BINARY), "--artifact-root", str(ROOT), "--output-root", str(root),
            "--pool", "fixed", "--fixed-universe", str(members), "--horizon", "60", "--model", "mlp",
        ],
        check=True,
    )
    return root


def raw_stock_grid(code: str, dates: list) -> pl.DataFrame:
    slots = pl.DataFrame(
        {
            "slot": [0, 1, 2, 3],
            "session": ["AM", "AM", "PM", "PM"],
            "time_block": pl.Series([0, 1, 0, 1], dtype=pl.Int16),
        }
    )
    grid = pl.DataFrame({"trade_date": dates}).join(slots, how="cross")
    shards = sorted((ROOT / f"intervals_by_stock/ts_code={code}").glob("*.parquet"))
    if not shards:
        raise RuntimeError(f"missing interval shards for {code}")
    raw = (
        pl.scan_parquet(shards)
        .filter(pl.col("horizon_minutes") == 60)
        .select("trade_date", "session", "time_block", "rv_1m", "return", "structural_complete")
        .collect()
        .unique(["trade_date", "session", "time_block"], keep="last")
    )
    return grid.join(raw, on=["trade_date", "session", "time_block"], how="left").sort(
        ["trade_date", "slot"]
    )


def build_causal_observation(code: str, window: int, split_start, dates: list) -> Path:
    destination = OUTPUT / (
        f"observations/preprocessing=causal_heldout/window={window}/horizon=60/"
        f"stock={code}/observations.parquet"
    )
    if destination.exists():
        return destination
    joined = raw_stock_grid(code, dates)
    observed = joined["structural_complete"].fill_null(False).to_numpy()
    raw_rv = joined["rv_1m"].to_numpy().astype(float)
    raw_return = joined["return"].to_numpy().astype(float)
    raw_rv[~observed] = np.nan
    raw_return[~observed] = np.nan
    fit_mask = np.repeat(np.asarray(dates) < split_start, 4)
    filled_rv, _ = author_transform(raw_rv, clip=False, fit_mask=fit_mask)
    clipped_rv, rv_bounds = author_transform(raw_rv, clip=True, fit_mask=fit_mask)
    clipped_return, return_bounds = author_transform(raw_return, clip=True, fit_mask=fit_mask)
    if rv_bounds is None or return_bounds is None:
        raise RuntimeError(f"empty causal fitting history for {code}, window {window}")
    log_rv = np.where(np.isfinite(clipped_rv), np.log(clipped_rv + 1e-16), np.nan)
    output = joined.select("trade_date", "slot", "session", "time_block").with_columns(
        pl.lit(code).alias("ts_code"),
        pl.Series("log_rv", log_rv),
        pl.Series("return", clipped_return),
        pl.lit(True).alias("is_member"),
        pl.Series("is_observed", observed),
        pl.Series("rv_zero_before_clip", filled_rv == 0.0),
    )
    atomic_parquet(output, destination)
    atomic_json(
        {
            "ts_code": code,
            "window": window,
            "fit_end_exclusive": str(split_start),
            "rv_bounds": rv_bounds,
            "return_bounds": return_bounds,
        },
        destination.parent / "clipping_bounds.json",
    )
    return destination


def build_feature(observation: Path, preprocessing: str, window: int, scheme: str, code: str) -> Path:
    # Retrospective observations are identical across test windows, so every
    # window reuses the already-materialized window=2 feature set.
    feature_window = "2" if preprocessing == "retrospective" else str(window)
    destination = OUTPUT / (
        f"features/preprocessing={preprocessing}/window={feature_window}/scheme={scheme}/"
        f"stock={code}/rows.parquet"
    )
    if destination.exists():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            str(FEATURE_BINARY), "--input", str(observation), "--market-input", str(MARKET),
            "--output", str(destination), "--horizon", "60", "--model", "mlp",
            "--scheme", scheme, "--zero-policy", "origin-and-target",
        ],
        check=True,
        capture_output=True,
    )
    return destination


def build_lasso_feature(observation: Path, preprocessing: str, window: int, code: str) -> Path:
    feature_window = "2" if preprocessing == "retrospective" else str(window)
    destination = OUTPUT / (
        f"features_lasso/preprocessing={preprocessing}/window={feature_window}/"
        f"stock={code}/rows.parquet"
    )
    if destination.exists():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            str(FEATURE_BINARY), "--input", str(observation), "--market-input", str(MARKET),
            "--output", str(destination), "--horizon", "60", "--model", "lasso",
            "--scheme", "universal", "--zero-policy", "origin-and-target",
        ],
        check=True,
        capture_output=True,
    )
    return destination


def test_slice(frame: pl.DataFrame, window: int, windows: list, dates: list) -> pl.DataFrame:
    _, end, finish = windows[window]
    condition = pl.col("sample_eligible") & (pl.col("trade_date") >= dates[end])
    if finish < len(dates):
        condition &= pl.col("trade_date") < dates[finish]
    return frame.filter(condition).sort(["trade_date", "ts_code", "session", "time_block"])


def evaluate_variant(
    preprocessing: str,
    selected: pl.DataFrame,
    retrospective_root: Path,
    dates: list,
    windows: list,
) -> pl.DataFrame:
    predictions = []
    for window in pilot.TEST_WINDOWS:
        print(f"[{preprocessing}] window={window}: preparing features", flush=True)
        split_start = dates[windows[window][1]]
        feature_frames: dict[str, list[pl.DataFrame]] = {scheme: [] for scheme in SCHEMES}
        lasso_frames = []
        for code in selected["ts_code"].to_list():
            if preprocessing == "retrospective":
                observation = retrospective_root / f"stock={code}/observations.parquet"
            else:
                observation = build_causal_observation(code, window, split_start, dates)
            for scheme in SCHEMES:
                path = build_feature(observation, preprocessing, window, scheme, code)
                feature_frames[scheme].append(pl.read_parquet(path))
            lasso_frames.append(
                pl.read_parquet(build_lasso_feature(observation, preprocessing, window, code))
            )
        combined = {scheme: pl.concat(feature_frames[scheme]) for scheme in SCHEMES}
        combined_lasso = pl.concat(lasso_frames)
        tests = {scheme: test_slice(combined[scheme], window, windows, dates) for scheme in SCHEMES}
        test_lasso = test_slice(combined_lasso, window, windows, dates)
        expected = tests["universal"].select(pilot.KEYS[:-1] + ["target_log_rv"])
        if not expected.equals(tests["augmented"].select(expected.columns)):
            raise RuntimeError(f"{preprocessing} window {window}: universal/augmented samples differ")
        if not expected.equals(test_lasso.select(expected.columns)):
            raise RuntimeError(f"{preprocessing} window {window}: MLP/LASSO samples differ")
        part_root = OUTPUT / f"prediction_parts/preprocessing={preprocessing}/window={window}"
        part_root.mkdir(parents=True, exist_ok=True)
        ols_path = part_root / "model=ols_unseen.parquet"
        if ols_path.exists():
            print(f"[{preprocessing}] window={window}: reusing ols_unseen", flush=True)
            predictions.append(pl.read_parquet(ols_path))
        else:
            print(f"[{preprocessing}] window={window}: running ols_unseen", flush=True)
            prediction = pilot.ols_unseen_prediction(
                combined["universal"], tests["universal"], window
            )
            atomic_parquet(prediction, ols_path)
            predictions.append(prediction)
        for scheme in SCHEMES:
            model = f"ols_{scheme}"
            part_path = part_root / f"model={model}.parquet"
            if part_path.exists():
                print(f"[{preprocessing}] window={window}: reusing {model}", flush=True)
                predictions.append(pl.read_parquet(part_path))
            else:
                print(f"[{preprocessing}] window={window}: running {model}", flush=True)
                prediction = pooled_ols_prediction(tests[scheme], scheme, window)
                atomic_parquet(prediction, part_path)
                predictions.append(prediction)
        lasso_path = part_root / "model=lasso_universal.parquet"
        if lasso_path.exists():
            print(f"[{preprocessing}] window={window}: reusing lasso_universal", flush=True)
            predictions.append(pl.read_parquet(lasso_path))
        else:
            print(f"[{preprocessing}] window={window}: running lasso_universal", flush=True)
            prediction = pooled_lasso_prediction(test_lasso, window)
            atomic_parquet(prediction, lasso_path)
            predictions.append(prediction)
        for model_name in ("mlp", "lstm"):
            for scheme in SCHEMES:
                model = f"{model_name}_{scheme}"
                part_path = part_root / f"model={model}.parquet"
                if part_path.exists():
                    print(f"[{preprocessing}] window={window}: reusing {model}", flush=True)
                    predictions.append(pl.read_parquet(part_path))
                else:
                    print(f"[{preprocessing}] window={window}: running {model}", flush=True)
                    prediction = isolated_neural_prediction(
                        tests[scheme], model_name, scheme, window
                    )
                    atomic_parquet(prediction, part_path)
                    predictions.append(prediction)
    result = pl.concat(predictions).with_columns(pl.lit(preprocessing).alias("preprocessing"))
    counts = result.group_by("model").len()
    if counts["len"].n_unique() != 1:
        raise RuntimeError(f"{preprocessing}: models have unequal OOS row counts")
    reference = result.filter(pl.col("model") == MODELS[0]).select(pilot.KEYS).sort(pilot.KEYS)
    for model in MODELS[1:]:
        keys = result.filter(pl.col("model") == model).select(pilot.KEYS).sort(pilot.KEYS)
        if not reference.equals(keys):
            raise RuntimeError(f"{preprocessing}: OOS keys differ for {model}")
    return result


def add_losses(frame: pl.DataFrame) -> pl.DataFrame:
    result = frame.with_columns(
        (pl.col("target_log_rv") - pl.col("prediction_log_rv")).alias("error")
    ).with_columns(
        pl.col("error").pow(2).alias("log_mse"),
        (pl.col("error").exp() - pl.col("error") - 1).alias("qlike"),
        (
            100.0 * (0.4**2 / 2.0 * (pl.col("error") / 2.0).exp()
                     - 0.4**2 / (2.0 * 2.0) * pl.col("error").exp())
        ).alias("ru_percent"),
    )
    if not all(result[column].is_finite().all() for column in ("log_mse", "qlike", "ru_percent")):
        raise RuntimeError("nonfinite loss or realized utility")
    return result


def paired_tests(result: pl.DataFrame) -> tuple[list[dict], pl.DataFrame]:
    daily = (
        result.group_by("preprocessing", "trade_date", "model", "ts_code")
        .agg(pl.col("qlike", "log_mse").mean())
        .group_by("preprocessing", "trade_date", "model")
        .agg(pl.col("qlike", "log_mse").mean())
        .sort("trade_date")
    )
    atomic_parquet(daily, OUTPUT / "daily_losses.parquet")
    tests = []
    for preprocessing in VARIANTS:
        subset = daily.filter(pl.col("preprocessing") == preprocessing)
        for metric in ("qlike", "log_mse"):
            wide = subset.select("trade_date", "model", metric).pivot(
                on="model", index="trade_date", values=metric
            )
            for model in (name for name in MODELS if name != "ols_unseen"):
                difference = wide[model].to_numpy() - wide["ols_unseen"].to_numpy()
                tests.append(
                    {
                        "preprocessing": preprocessing,
                        "left": model,
                        "right": "ols_unseen",
                        "metric": metric,
                        "difference": "left_loss_minus_right_loss",
                        "negative_favors": model,
                        **dm_test(difference, bandwidth=5),
                        "block_bootstrap_95pct": block_bootstrap_ci(
                            difference, block_length=5, reps=5000, seed=42
                        ),
                    }
                )
    return tests, daily


def mcs_results(daily: pl.DataFrame) -> dict[str, dict]:
    results = {}
    for preprocessing in VARIANTS:
        wide = (
            daily.filter(pl.col("preprocessing") == preprocessing)
            .select("trade_date", "model", "qlike")
            .pivot(on="model", index="trade_date", values="qlike")
            .sort("trade_date")
        )
        if any(name not in wide.columns for name in MODELS):
            raise RuntimeError(f"missing MCS candidate under {preprocessing}")
        results[preprocessing] = model_confidence_set(
            wide.select(MODELS).to_numpy(), list(MODELS),
            size=0.05, reps=5000, block_size=5, seed=42,
        )
    return results


def robustness_comparison(result: pl.DataFrame) -> pl.DataFrame:
    index = pilot.KEYS + ["model"]
    left = result.filter(pl.col("preprocessing") == "retrospective").select(
        index + ["prediction_log_rv", "qlike", "log_mse"]
    )
    right = result.filter(pl.col("preprocessing") == "causal_heldout").select(
        index + ["prediction_log_rv", "qlike", "log_mse"]
    )
    joined = left.join(right, on=index, how="inner", suffix="_causal")
    if joined.height != left.height or joined.height != right.height:
        raise RuntimeError("retrospective and causal variants do not have identical evaluation keys")
    return joined.group_by("model").agg(
        (pl.col("prediction_log_rv_causal") - pl.col("prediction_log_rv"))
        .abs().mean().alias("prediction_mean_abs_change"),
        (pl.col("qlike_causal") - pl.col("qlike")).mean().alias("causal_minus_retrospective_qlike"),
        (pl.col("log_mse_causal") - pl.col("log_mse")).mean().alias(
            "causal_minus_retrospective_log_mse"
        ),
        pl.len().alias("rows"),
    ).sort("model")


def stock_aggregation_robustness(per_stock: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for preprocessing in VARIANTS:
        for model in MODELS:
            subset = per_stock.filter(
                (pl.col("preprocessing") == preprocessing) & (pl.col("model") == model)
            ).sort("ts_code")
            values = subset["qlike"].to_numpy()
            worst = int(np.argmax(values))
            leave_one_out = (values.sum() - values) / (len(values) - 1)
            rows.append(
                {
                    "preprocessing": preprocessing,
                    "model": model,
                    "median_stock_qlike": float(np.median(values)),
                    "leave_one_out_mean_min": float(leave_one_out.min()),
                    "leave_one_out_mean_max": float(leave_one_out.max()),
                    "worst_stock": subset["ts_code"][worst],
                    "worst_stock_qlike": float(values[worst]),
                    "mean_excluding_worst_stock": float(leave_one_out[worst]),
                }
            )
    return pl.DataFrame(rows).sort(["preprocessing", "median_stock_qlike"])


def report(
    summary: pl.DataFrame,
    robustness: pl.DataFrame,
    stock_robustness: pl.DataFrame,
    per_stock: pl.DataFrame,
    tests: list[dict],
    mcs: dict[str, dict],
    selected: pl.DataFrame,
) -> None:
    summary_rows = "\n".join(
        f"| {row['preprocessing']} | {row['model']} | {row['stock_equal_qlike']:.6f} | "
        f"{row['stock_equal_log_mse']:.6f} | {row['stock_equal_ru_percent']:.6f} | {row['stocks']} |"
        for row in summary.to_dicts()
    )
    robustness_rows = "\n".join(
        f"| {row['model']} | {row['prediction_mean_abs_change']:.6f} | "
        f"{row['causal_minus_retrospective_qlike']:+.6f} | "
        f"{row['causal_minus_retrospective_log_mse']:+.6f} |"
        for row in robustness.to_dicts()
    )
    stock_robustness_rows = "\n".join(
        f"| {row['preprocessing']} | {row['model']} | {row['median_stock_qlike']:.6f} | "
        f"[{row['leave_one_out_mean_min']:.6f}, {row['leave_one_out_mean_max']:.6f}] | "
        f"{row['worst_stock']} ({row['worst_stock_qlike']:.6f}) | "
        f"{row['mean_excluding_worst_stock']:.6f} |"
        for row in stock_robustness.to_dicts()
    )
    stock_rows = "\n".join(
        f"| {row['selection_rank']} | {row['ts_code']} | {row['name']} | {row['list_date']} | "
        f"{row['full_days_2021_2023']} | {row['amount_cny_2021_2023'] / 1e8:.1f} |"
        for row in selected.to_dicts()
    )
    primary_lines = []
    for preprocessing in VARIANTS:
        item = next(
            row for row in tests
            if row["preprocessing"] == preprocessing
            and row["left"] == "lstm_augmented"
            and row["metric"] == "qlike"
        )
        primary_lines.append(
            f"- `{preprocessing}`：LSTM Augmented相对OLS Unseen的日度QLIKE差"
            f"为{item['mean_difference']:.6f}，DM p={item['pvalue']:.6g}，5日块bootstrap 95%区间"
            f"[{item['block_bootstrap_95pct'][0]:.6f}, {item['block_bootstrap_95pct'][1]:.6f}]。"
        )
    causal_pair = (
        per_stock.filter(
            (pl.col("preprocessing") == "causal_heldout")
            & pl.col("model").is_in(["lstm_augmented", "ols_unseen"])
        )
        .pivot(on="model", index="ts_code", values="qlike")
        .with_columns((pl.col("lstm_augmented") - pl.col("ols_unseen")).alias("difference"))
        .sort("difference", descending=True)
    )
    wins = causal_pair.filter(pl.col("difference") < 0).height
    loser = causal_pair.row(0, named=True)
    (OUTPUT / "REPORT.md").write_text(
        "# Table 4未见股票扩展试验：2021年上市的16只股票（60分钟）\n\n"
        "## 设计\n\n"
        "股票选择只使用2021--2023年信息：固定81之外、2021年上市、截至2026-08-28仍有数据、"
        "至少600个完整交易日且覆盖率不低于95%，再按2021--2023年成交额排序取前16只。"
        "固定81 pooled OLS/LASSO系数与MLP/LSTM checkpoint完全冻结；测试为滚动窗2--4"
        "（始于2024-04-10）。"
        "OLS Unseen按股票、按测试窗只用该窗之前的自身历史估计。\n\n"
        "两种预处理口径：`retrospective`复现作者兼容的全样本截尾；`causal_heldout`只用每个"
        "测试窗之前的未见股票历史估计该股票RV和收益率截尾边界。后者仍保留冻结checkpoint"
        "所对应的固定81市场RV口径，因此是“未见股票自身预处理”的因果稳健性检验，不是全流程"
        "严格PIT重训。\n\n"
        "## 股票等权结果\n\n"
        "| 预处理 | 模型 | QLIKE | log MSE | RU (%) | 股票数 |\n"
        "|---|---|---:|---:|---:|---:|\n"
        + summary_rows
        + "\n\nRU按论文Eq. (21)、SR=0.4、风险厌恶系数2计算，无交易成本；完美预测锚点为4%。"
        "\n\n## 5% QLIKE MCS\n\n"
        + "\n".join(
            f"- `{preprocessing}`保留：{', '.join(mcs[preprocessing]['included'])}。"
            for preprocessing in VARIANTS
        )
        + "\n\nMCS采用股票内日均后股票等权的日度QLIKE、5日循环块、5000次、seed 42；"
        "只对当前8个可核验候选成立。\n"
        + "\n\n## 因果截尾相对回顾式截尾的变化\n\n"
        "正的损失变化表示因果截尾下损失更高。\n\n"
        "| 模型 | 预测绝对变化均值 | QLIKE变化 | log MSE变化 |\n|---|---:|---:|---:|\n"
        + robustness_rows
        + "\n\n## 跨股票稳健性\n\n"
        "均值对单只股票可能敏感，因此同时报告股票QLIKE中位数与16个leave-one-stock-out均值的范围。"
        "“去掉最差股均值”是事后敏感性诊断，不替代主结果。\n\n"
        "| 预处理 | 模型 | 股票中位QLIKE | LOO均值范围 | 最差股票（QLIKE） | 去掉最差股均值 |\n"
        "|---|---|---:|---:|---|---:|\n"
        + stock_robustness_rows
        + f"\n\n因果口径下，LSTM Augmented在{wins}/16只股票上优于OLS Unseen。唯一未胜出的股票"
        f"为`{loser['ts_code']}`，QLIKE差仅为{loser['difference']:+.6f}。OLS Unseen的股票等权"
        "均值受`001203.SZ`的极端QLIKE明显影响，因此正文解释应同时引用中位数及LOO范围。\n"
        + "\n\n## 主配对检验\n\n"
        + "\n".join(primary_lines)
        + "\n\n## 入选股票\n\n"
        "| 排名 | 代码 | 名称 | 上市日 | 2021--2023完整日 | 成交额（亿元） |\n"
        "|---:|---|---|---:|---:|---:|\n"
        + stock_rows
        + "\n\n## 结论边界\n\n"
        "这是60分钟版本的Table 4扩展验证，包含当前8个可核验候选，股票数已达到论文Table 4"
        "的16只规模，但不是论文原始16只股票，也尚未覆盖10/30/65分钟和日频；Augmented LASSO"
        "无可核验入口，XGBoost按当前研究决定不纳入。因此可用于检验现有模型的跨股票迁移性，"
        "不能直接宣称完整复现论文Table 4。\n",
        encoding="utf-8",
    )


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    selected = pilot.select_candidates(16)
    selected.write_csv(OUTPUT / "selected_stocks.csv")
    dates = calendar_dates()
    windows = pilot.fitting_windows(len(dates))
    retrospective_root = build_retrospective_observations(selected)
    results = [
        evaluate_variant(preprocessing, selected, retrospective_root, dates, windows)
        for preprocessing in VARIANTS
    ]
    result = add_losses(pl.concat(results)).sort(["preprocessing", "model", *pilot.KEYS])
    atomic_parquet(result, OUTPUT / "predictions.parquet")
    per_stock = result.group_by("preprocessing", "model", "ts_code").agg(
        pl.col("qlike", "log_mse", "ru_percent").mean()
    ).sort(["preprocessing", "model", "ts_code"])
    per_stock.write_csv(OUTPUT / "per_stock.csv")
    summary = per_stock.group_by("preprocessing", "model").agg(
        pl.col("qlike").mean().alias("stock_equal_qlike"),
        pl.col("log_mse").mean().alias("stock_equal_log_mse"),
        pl.col("ru_percent").mean().alias("stock_equal_ru_percent"),
        pl.len().alias("stocks"),
    ).sort(["preprocessing", "stock_equal_qlike"])
    summary.write_csv(OUTPUT / "summary.csv")
    tests, daily = paired_tests(result)
    atomic_json(tests, OUTPUT / "paired_tests.json")
    mcs = mcs_results(daily)
    atomic_json(mcs, OUTPUT / "mcs.json")
    robustness = robustness_comparison(result)
    robustness.write_csv(OUTPUT / "preprocessing_robustness.csv")
    stock_robustness = stock_aggregation_robustness(per_stock)
    stock_robustness.write_csv(OUTPUT / "stock_aggregation_robustness.csv")
    report(summary, robustness, stock_robustness, per_stock, tests, mcs, selected)
    rows_per_model = (
        result.group_by("preprocessing", "model").len().sort(["preprocessing", "model"])
    )
    linear_inputs = [
        ROOT / f"experiments_fixed81_zero_filtered/horizon=60/model=ols/scheme={scheme}/models.json"
        for scheme in SCHEMES
    ] + [
        ROOT / (
            "experiments_fixed81_zero_filtered/horizon=60/model=lasso/scheme=universal/"
            f"window={window}/models.json"
        )
        for window in range(19)
    ]
    atomic_json(
        {
            "asset": "table4_unseen_2021_expanded_60m",
            "horizon": 60,
            "selection_information_end": "2023-12-31",
            "test_start": "2024-04-10",
            "selection": (
                "2021 listings outside fixed81; >=600 full days and >=95% coverage in 2021-2023; "
                "top 16 by 2021-2023 turnover"
            ),
            "stocks": selected["ts_code"].to_list(),
            "test_windows": list(pilot.TEST_WINDOWS),
            "preprocessing": list(VARIANTS),
            "models": list(MODELS),
            "rows": rows_per_model.to_dicts(),
            "pooled_model_refit": False,
            "ols_unseen_refit": True,
            "mcs": "QLIKE; daily within-stock mean then equal-stock mean; circular 5-day blocks; 5000 reps; seed42; size 5%",
            "realized_utility": "Equation 21; SR=0.4; gamma=2; stock equal; no transaction costs",
            "market_proxy": "frozen fixed81 inclusive equal-weight market log RV",
            "causal_scope": "held-out stock RV and return clipping bounds only",
            "inputs": {
                str(path): pilot.digest(path)
                for path in (MARKET, FEATURE_BINARY, OBSERVATION_BINARY, Path(__file__), *linear_inputs)
            },
        },
        OUTPUT / "manifest.json",
    )
    print(json.dumps({"summary": summary.to_dicts(), "robustness": robustness.to_dicts()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
