"""Small Table 4 transfer pilot on liquid stocks listed in 2021.

Selection uses only 2021--2023 liquidity and coverage. Existing fixed81 pooled
MLP/LSTM checkpoints are applied without refitting; only the per-stock OLS
Unseen benchmark is estimated from each unseen stock's own pre-test history.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
import subprocess

import numpy as np
import polars as pl

from intraday_volatility.evaluation import block_bootstrap_ci, dm_test
from intraday_volatility.io import atomic_json, atomic_parquet


PROJECT = Path(__file__).resolve().parent.parent
ROOT = PROJECT / "artifacts/research_v3_author"
LAKE = Path("/Users/alanmxy/Documents/Quant_Alpha/A_stock_database/lake")
OUTPUT = ROOT / "table4_unseen_pilot_2021"
HORIZON = 60
TEST_WINDOWS = (2, 3, 4)
KEYS = ["ts_code", "trade_date", "target_trade_date", "session", "time_block", "window"]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_candidates(limit: int = 5) -> pl.DataFrame:
    instruments = pl.read_parquet(ROOT / "reference/instruments.parquet")
    fixed = pl.read_parquet(ROOT / "reference/fixed_universe/members.parquet").select("ts_code")
    available = [path.name.removeprefix("ts_code=") for path in (ROOT / "intervals_by_stock").glob("ts_code=*")]
    eligible = (
        instruments.join(fixed, on="ts_code", how="anti")
        .filter(
            pl.col("list_date").is_between(20210101, 20211231)
            & (pl.col("last_observed_date") >= date(2026, 8, 28))
            & pl.col("ts_code").is_in(available)
        )
        .select("ts_code", "name", "list_date", "industry", "market")
    )
    daily_files = [LAKE / f"canonical/daily_aggregated/year={year}/daily.parquet" for year in (2021, 2022, 2023)]
    liquidity = (
        pl.scan_parquet(daily_files)
        .filter(pl.col("ts_code").is_in(eligible["ts_code"].implode()))
        .group_by("ts_code")
        .agg(
            pl.len().alias("calendar_rows_2021_2023"),
            pl.col("is_full_session").sum().alias("full_days_2021_2023"),
            pl.col("amount_cny").filter(pl.col("is_full_session")).sum().alias("amount_cny_2021_2023"),
        )
        .collect()
    )
    selected = (
        eligible.join(liquidity, on="ts_code")
        .with_columns(
            (pl.col("full_days_2021_2023") / pl.col("calendar_rows_2021_2023")).alias("coverage_2021_2023")
        )
        .filter((pl.col("full_days_2021_2023") >= 600) & (pl.col("coverage_2021_2023") >= 0.95))
        .sort(["amount_cny_2021_2023", "ts_code"], descending=[True, False])
        .head(limit)
        .with_row_index("selection_rank", offset=1)
    )
    if selected.height != limit:
        raise RuntimeError("insufficient pre-test unseen candidates")
    return selected


def build_observations(selected: pl.DataFrame) -> Path:
    observation_root = OUTPUT / "observations/horizon=60"
    if (observation_root / "market_observations.parquet").exists():
        return observation_root
    members = OUTPUT / "members.parquet"
    atomic_parquet(selected.select("ts_code"), members)
    binary = PROJECT / "rust/target/release/intraday-vol-observations-v3-rust"
    subprocess.run(
        [
            str(binary), "--artifact-root", str(ROOT), "--output-root", str(observation_root),
            "--pool", "fixed", "--fixed-universe", str(members), "--horizon", "60", "--model", "mlp",
        ],
        check=True,
    )
    return observation_root


def fitting_windows(calendar_length: int) -> list[tuple[int, int, int]]:
    return [(20, end, min(end + 250, calendar_length)) for end in range(1020, calendar_length, 250)]


def load_checkpoint(model_name: str, scheme: str, window: int, width: int):
    import torch
    from intraday_volatility.fixed81_estimators import author_mlp, paper_lstm

    if model_name == "mlp":
        run = ROOT / f"experiments_fixed81_zero_filtered_mps/horizon=60/model=mlp/scheme={scheme}"
    else:
        run = ROOT / f"experiments_fixed81/model=lstm/scheme={scheme}/horizon=60"
    window_root = run / f"window={window}"
    entry = json.loads((window_root / "models.json").read_text())["models"][0]
    checkpoints = entry["checkpoint_hashes"]
    for relative, expected in checkpoints.items():
        path = window_root / relative
        if digest(path) != expected:
            raise RuntimeError(f"checkpoint hash mismatch: {path}")
    weights = next(window_root / relative for relative in checkpoints if relative.endswith("weights.pt"))
    stats_path = next(window_root / relative for relative in checkpoints if relative.endswith("normalization.npz"))
    if entry["feature_columns"] != [f"f_{index:04}" for index in range(width)]:
        raise RuntimeError("checkpoint feature order differs from pilot")
    model = author_mlp(width) if model_name == "mlp" else paper_lstm(80, 2 if scheme == "augmented" else 1)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    return model, np.load(stats_path)


def neural_prediction(frame: pl.DataFrame, model_name: str, scheme: str, window: int) -> pl.DataFrame:
    import torch

    width = 160 if scheme == "augmented" else 80
    columns = [f"f_{index:04}" for index in range(width)]
    model, stats = load_checkpoint(model_name, scheme, window, width)
    values = frame.select(columns).to_numpy()
    normalized = ((values - stats["x_mean"]) / np.sqrt(stats["x_variance"])).astype(np.float32)
    batches = []
    with torch.no_grad():
        for offset in range(0, len(normalized), 4096):
            batches.append(model(torch.from_numpy(normalized[offset:offset + 4096])).view(-1).numpy().astype(np.float64))
    prediction = np.concatenate(batches) * np.sqrt(stats["y_variance"]) + stats["y_mean"]
    return frame.select(KEYS[:-1] + ["target_log_rv"]).with_columns(
        pl.lit(window).alias("window"),
        pl.Series("prediction_log_rv", prediction),
        pl.lit(f"{model_name}_{scheme}").alias("model"),
    ).select(KEYS + ["target_log_rv", "prediction_log_rv", "model"])


def ols_unseen_prediction(frame: pl.DataFrame, test: pl.DataFrame, window: int) -> pl.DataFrame:
    columns = [f"f_{index:04}" for index in range(80)]
    records = []
    test_start = test["trade_date"].min()
    for code in test["ts_code"].unique().sort().to_list():
        train = frame.filter((pl.col("ts_code") == code) & pl.col("sample_eligible") & (pl.col("trade_date") < test_start))
        current = test.filter(pl.col("ts_code") == code)
        if train.height < 2 * (len(columns) + 1):
            raise RuntimeError(f"too little unseen OLS history for {code}: {train.height}")
        x = np.column_stack([np.ones(train.height), train.select(columns).to_numpy()])
        beta = np.linalg.lstsq(x, train["target_log_rv"].to_numpy(), rcond=None)[0]
        prediction = np.column_stack([np.ones(current.height), current.select(columns).to_numpy()]) @ beta
        records.append(current.select(KEYS[:-1] + ["target_log_rv"]).with_columns(
            pl.lit(window).alias("window"), pl.Series("prediction_log_rv", prediction),
            pl.lit("ols_unseen").alias("model"),
        ).select(KEYS + ["target_log_rv", "prediction_log_rv", "model"]))
    return pl.concat(records)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    selected = select_candidates()
    selected.write_csv(OUTPUT / "selected_stocks.csv")
    observations = build_observations(selected)
    feature_binary = PROJECT / "rust/target/release/intraday-vol-features-v3-rust"
    market = ROOT / "observations_fixed81_zero_flags/horizon=60/market_observations.parquet"
    calendar = (
        pl.read_parquet(ROOT / "reference/trading_calendar.parquet")
        .filter(pl.col("is_observed_market_day")).sort("trade_date")["trade_date"].to_list()
    )
    windows = fitting_windows(len(calendar))
    features: dict[str, dict[str, pl.DataFrame]] = {scheme: {} for scheme in ("universal", "augmented")}
    for scheme in features:
        for code in selected["ts_code"].to_list():
            destination = OUTPUT / f"features/scheme={scheme}/stock={code}/rows.parquet"
            destination.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    str(feature_binary), "--input", str(observations / f"stock={code}/observations.parquet"),
                    "--market-input", str(market), "--output", str(destination), "--horizon", "60",
                    "--model", "mlp", "--scheme", scheme, "--zero-policy", "origin-and-target",
                ],
                check=True, capture_output=True,
            )
            features[scheme][code] = pl.read_parquet(destination)

    predictions = []
    for window in TEST_WINDOWS:
        _, end, finish = windows[window]
        left, right = calendar[end], calendar[finish] if finish < len(calendar) else None
        tests = {}
        for scheme in features:
            combined = pl.concat(features[scheme].values())
            condition = pl.col("sample_eligible") & (pl.col("trade_date") >= left)
            if right is not None:
                condition &= pl.col("trade_date") < right
            tests[scheme] = combined.filter(condition).sort(["trade_date", "ts_code", "session", "time_block"])
        expected = tests["universal"].select(KEYS[:-1] + ["target_log_rv"])
        if not expected.equals(tests["augmented"].select(expected.columns)):
            raise RuntimeError("universal and augmented unseen samples differ")
        predictions.append(ols_unseen_prediction(pl.concat(features["universal"].values()), tests["universal"], window))
        for model_name in ("mlp", "lstm"):
            for scheme in ("universal", "augmented"):
                predictions.append(neural_prediction(tests[scheme], model_name, scheme, window))

    result = pl.concat(predictions).sort(["model", *KEYS])
    model_names = result["model"].unique().sort().to_list()
    key_counts = result.group_by("model").len()
    if key_counts["len"].n_unique() != 1:
        raise RuntimeError("pilot models do not share the same OOS row count")
    reference = result.filter(pl.col("model") == model_names[0]).select(KEYS)
    for name in model_names[1:]:
        if not reference.equals(result.filter(pl.col("model") == name).select(KEYS)):
            raise RuntimeError(f"OOS keys differ for {name}")
    result = result.with_columns(
        (pl.col("target_log_rv") - pl.col("prediction_log_rv")).alias("error")
    ).with_columns(
        pl.col("error").pow(2).alias("log_mse"),
        (pl.col("error").exp() - pl.col("error") - 1).alias("qlike"),
    )
    atomic_parquet(result, OUTPUT / "predictions.parquet")
    by_stock = result.group_by("model", "ts_code").agg(pl.col("qlike", "log_mse").mean())
    by_stock.sort(["model", "ts_code"]).write_csv(OUTPUT / "per_stock.csv")
    summary = by_stock.group_by("model").agg(
        pl.col("qlike").mean().alias("stock_equal_qlike"),
        pl.col("log_mse").mean().alias("stock_equal_log_mse"),
        pl.len().alias("stocks"),
    ).sort("stock_equal_qlike")
    summary.write_csv(OUTPUT / "summary.csv")
    daily = result.group_by("trade_date", "model").agg(pl.col("qlike", "log_mse").mean()).sort("trade_date")
    atomic_parquet(daily, OUTPUT / "daily_losses.parquet")
    tests = []
    for metric in ("qlike", "log_mse"):
        wide = daily.select("trade_date", "model", metric).pivot(on="model", index="trade_date", values=metric)
        for name in ("mlp_universal", "mlp_augmented", "lstm_universal", "lstm_augmented"):
            difference = wide[name].to_numpy() - wide["ols_unseen"].to_numpy()
            tests.append({
                "left": name, "right": "ols_unseen", "metric": metric,
                "difference": "left_loss_minus_right_loss", "negative_favors": name,
                **dm_test(difference, bandwidth=5),
                "block_bootstrap_95pct": block_bootstrap_ci(difference, block_length=5, reps=5000, seed=42),
            })
    atomic_json(tests, OUTPUT / "paired_tests.json")
    primary = next(row for row in tests if row["left"] == "lstm_augmented" and row["metric"] == "qlike")
    lstm_wins = (
        by_stock.filter(pl.col("model").is_in(["lstm_augmented", "ols_unseen"]))
        .pivot(on="model", index="ts_code", values="qlike")
        .filter(pl.col("lstm_augmented") < pl.col("ols_unseen")).height
    )
    rows = "\n".join(
        f'| {row["model"]} | {row["stock_equal_qlike"]:.6f} | {row["stock_equal_log_mse"]:.6f} | {row["stocks"]} |'
        for row in summary.to_dicts()
    )
    (OUTPUT / "REPORT.md").write_text(
        "# Table 4未见股票小样本试验：2021年上市股票\n\n"
        "从固定81之外的2021年上市股票中，按2021--2023年完整交易日覆盖率和成交额预先选择5只。"
        "现有pooled神经网络checkpoint完全冻结；测试使用第2--4滚动窗，从2024-04-10开始。"
        "OLS Unseen仅使用每只股票在相应测试窗之前的自身历史单独估计。\n\n"
        "| 模型 | 股票等权QLIKE | 股票等权log MSE | 股票数 |\n|---|---:|---:|---:|\n"
        + rows
        + f"\n\nLSTM Augmented在{lstm_wins}/5只股票上的QLIKE均低于OLS Unseen。"
        f"其日度配对QLIKE差为{primary['mean_difference']:.6f}"
        f"（DM p={primary['pvalue']:.6g}；5日块bootstrap 95%区间"
        f"[{primary['block_bootstrap_95pct'][0]:.6f}, {primary['block_bootstrap_95pct'][1]:.6f}]).\n"
        + "\n\n这是可行性小样本，不是最终Table 4。观测截尾沿用现有的回顾式作者兼容流程；"
        "在作严格PIT声明前，必须披露该限制或补充因果截尾稳健性版本。\n",
        encoding="utf-8",
    )
    atomic_json(
        {
            "asset": "table4_unseen_pilot_2021", "horizon": 60,
            "selection_information_end": "2023-12-31", "test_start": "2024-04-10",
            "selection": "2021 listings outside fixed81; >=600 full days and >=95% coverage in 2021-2023; top five by 2021-2023 turnover",
            "stocks": selected["ts_code"].to_list(), "test_windows": list(TEST_WINDOWS),
            "models": model_names, "rows_per_model": int(key_counts["len"][0]),
            "pooled_model_refit": False, "ols_unseen_refit": True,
            "market_proxy": "frozen fixed81 inclusive equal-weight market log RV",
            "known_limitation": "retrospective full-sample clipping retained for compatibility with existing checkpoints",
            "inputs": {str(path): digest(path) for path in [market, feature_binary, Path(__file__)]},
        },
        OUTPUT / "manifest.json",
    )
    print(json.dumps({"selected": selected.to_dicts(), "summary": summary.to_dicts()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
