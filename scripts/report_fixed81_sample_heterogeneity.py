"""Exploratory 30-minute stock and subgroup diagnostics from frozen predictions."""
from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from intraday_volatility.evaluation import add_losses

plt.rcParams["font.family"] = "PingFang SC"
plt.rcParams["axes.unicode_minus"] = False


KEYS = ["trade_date", "ts_code", "session", "time_block"]
COMPARISONS = {
    "lstm_market_increment": ("lstm_universal", "lstm_augmented"),
    "ols_pooling": ("ols_single", "ols_universal"),
    "ols_market_increment": ("ols_universal", "ols_augmented"),
}
NAMES = sorted({name for pair in COMPARISONS.values() for name in pair})


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_prediction_paths(root: Path) -> dict[str, Path]:
    manifest = json.loads((root / "reports_current/horizon=30/manifest.json").read_text())
    paths = {}
    for name in NAMES:
        model, scheme = name.split("_", 1)
        hits = [Path(p) for p in manifest["input_hashes"]
                if f"model={model}/scheme={scheme}/" in p and p.endswith("/predictions.parquet")]
        if len(hits) != 1:
            raise ValueError(f"expected one audited prediction file for {name}: {hits}")
        path = hits[0]
        if not path.is_file() or sha256(path) != manifest["input_hashes"][str(path)]:
            raise ValueError(f"missing or changed audited prediction: {path}")
        paths[name] = path
    return paths


def read_predictions(paths: dict[str, Path]) -> pl.DataFrame:
    base = None
    for name, path in paths.items():
        frame = pl.read_parquet(path).sort(KEYS)
        if frame.unique(KEYS).height != frame.height:
            raise ValueError(f"duplicate keys: {name}")
        required = KEYS + ["target_trade_date", "target_log_rv", "window"]
        if frame.select(required).null_count().sum_horizontal().item():
            raise ValueError(f"null key or target: {name}")
        if base is None:
            base = frame.select(required)
        elif not frame.select(required).equals(base.select(required)):
            raise ValueError(f"keys, target date, labels or windows differ: {name}")
        loss = add_losses(frame)
        base = base.with_columns(
            loss["qlike"].alias(f"{name}__qlike"),
            loss["log_mse"].alias(f"{name}__log_mse"),
        )
    assert base is not None
    if base.height != 696_314 or base["ts_code"].n_unique() != 81:
        raise ValueError("frozen report sample count changed")
    for comparison, (baseline, candidate) in COMPARISONS.items():
        base = base.with_columns(
            (pl.col(f"{baseline}__qlike") - pl.col(f"{candidate}__qlike")).alias(f"{comparison}__qlike"),
            (pl.col(f"{baseline}__log_mse") - pl.col(f"{candidate}__log_mse")).alias(f"{comparison}__log_mse"),
        )
    return base


def historical_liquidity(root: Path, codes: list[str], first_test: date) -> tuple[pl.DataFrame, dict]:
    paths = sorted(p for p in (root / "intervals").glob("year=*/trade_date=*/intervals.parquet")
                   if date.fromisoformat(p.parent.name.removeprefix("trade_date=")) < first_test)
    if not paths:
        raise FileNotFoundError("no prior interval files")
    stats = (pl.scan_parquet(paths, hive_partitioning=False)
             .filter((pl.col("horizon_minutes") == 10) & pl.col("ts_code").is_in(codes))
             .group_by("ts_code", "trade_date")
             .agg(pl.col("amount_cny").sum().alias("daily_amount_cny"))
             .group_by("ts_code")
             .agg(pl.col("daily_amount_cny").mean().alias("pretest_mean_daily_amount_cny"),
                  pl.len().alias("pretest_observed_days"))
             .collect(engine="streaming"))
    if stats.height != len(codes) or stats["ts_code"].n_unique() != len(codes):
        raise ValueError("historical liquidity did not cover all fixed stocks")
    stats = stats.sort("pretest_mean_daily_amount_cny", "ts_code")
    stats = stats.with_row_index("pretest_liquidity_rank", offset=1).with_columns(
        pl.when(pl.col("pretest_liquidity_rank") <= 27).then(pl.lit("低组（池内）"))
        .when(pl.col("pretest_liquidity_rank") <= 54).then(pl.lit("中组（池内）"))
        .otherwise(pl.lit("高组（池内）")).alias("liquidity_group"))
    file_fingerprint = hashlib.sha256("\n".join(
        f"{p}:{p.stat().st_size}:{p.stat().st_mtime_ns}" for p in paths).encode()).hexdigest()
    return stats, {"file_count": len(paths), "first": str(paths[0]), "last": str(paths[-1]),
                   "path_size_mtime_sha256": file_fingerprint}


def observation_quality(root: Path, predictions: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    files = sorted((root / "observations_fixed81_zero_flags/horizon=30").glob("stock=*/observations.parquet"))
    if len(files) != 81:
        raise ValueError(f"expected 81 observation files, got {len(files)}")
    obs = pl.read_parquet(files).sort("ts_code", "trade_date", "slot")
    target = obs.select("ts_code", "trade_date", "session", "time_block", "slot", "is_observed", "rv_zero_before_clip")
    target = target.with_columns(
        pl.col("trade_date").shift(-1).over("ts_code").alias("target_trade_date_from_observation"),
        pl.col("is_observed").shift(-1).over("ts_code").alias("target_is_observed"),
        pl.col("rv_zero_before_clip").shift(-1).over("ts_code").alias("target_zero_before_clip"),
    ).drop("slot")
    audit = predictions.select(KEYS + ["target_trade_date", "window", "lstm_market_increment__qlike"])
    audit = audit.join(target, on=KEYS, how="left", validate="m:1")
    if audit.height != predictions.height or audit["target_is_observed"].null_count():
        raise ValueError("observation flags missing for prediction keys")
    if not (audit["target_trade_date"] == audit["target_trade_date_from_observation"]).all():
        raise ValueError("next-observation target date differs from predictions")
    origin = obs.select(KEYS + ["is_observed", "rv_zero_before_clip"])
    audit = audit.join(origin, on=KEYS, how="left", validate="m:1")
    if audit["is_observed"].null_count():
        raise ValueError("origin observation flags missing")
    stock = audit.group_by("ts_code").agg(
        pl.len().alias("evaluated_rows"),
        pl.col("trade_date").n_unique().alias("evaluated_days"),
        pl.col("is_observed").not_().mean().alias("origin_unobserved_rate"),
        pl.col("target_is_observed").not_().mean().alias("target_unobserved_rate"),
        pl.col("rv_zero_before_clip").mean().alias("origin_zero_rate_in_evaluated"),
        pl.col("target_zero_before_clip").mean().alias("target_zero_rate_in_evaluated"),
    )
    return stock, audit


def build_bootstrap_weights(dates: list[date], block: int, reps: int, seed: int) -> np.ndarray:
    n = len(dates)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(reps, math.ceil(n / block)), dtype=np.int32)
    indexes = ((starts[:, :, None] + np.arange(block, dtype=np.int32)) % n).reshape(reps, -1)[:, :n]
    weights = np.zeros((reps, n), dtype=np.float32)
    np.add.at(weights, (np.arange(reps)[:, None], indexes), 1)
    return weights


def bootstrap_group_summary(
    daily: pl.DataFrame, stock_profile: pl.DataFrame, comparison: str, block: int, reps: int
) -> pl.DataFrame:
    dates = daily["trade_date"].unique().sort().to_list()
    codes = stock_profile["ts_code"].sort().to_list()
    date_index = {day: i for i, day in enumerate(dates)}
    code_index = {code: i for i, code in enumerate(codes)}
    values = np.zeros((len(dates), len(codes)), dtype=np.float64)
    counts = np.zeros_like(values)
    for day, code, value, count in daily.select("trade_date", "ts_code", comparison + "__qlike__sum", "n").iter_rows():
        values[date_index[day], code_index[code]] = value
        counts[date_index[day], code_index[code]] = count
    weights = build_bootstrap_weights(dates, block, reps, seed=42)
    totals = weights @ values
    observations = weights @ counts
    if np.any(observations == 0):
        raise ValueError("bootstrap produced a stock without evaluated observations")
    stock_means = totals / observations
    code_to_profile = {r["ts_code"]: r for r in stock_profile.to_dicts()}
    out = []
    for dimension in ["all", "liquidity_group", "market", "industry"]:
        names = [f"全部{len(codes)}股"] if dimension == "all" else sorted(stock_profile[dimension].unique().to_list())
        for name in names:
            selected = codes if dimension == "all" else [c for c in codes if code_to_profile[c][dimension] == name]
            idx = [code_index[c] for c in selected]
            draws = stock_means[:, idx].mean(axis=1)
            point = (values[:, idx].sum(axis=0) / counts[:, idx].sum(axis=0)).mean()
            low, high = np.quantile(draws, [.025, .975])
            out.append({"comparison": comparison, "dimension": dimension, "group": name,
                        "n_stocks": len(idx), "n_days": len(dates), "block_days": block,
                        "reps": reps, "point_qlike_improvement": float(point),
                        "ci_low": float(low), "ci_high": float(high)})
    return pl.DataFrame(out)


def bootstrap_exploratory_contrasts(daily: pl.DataFrame, profile: pl.DataFrame, reps: int) -> pl.DataFrame:
    """Paired date-block intervals for two post-result exploratory differences."""
    dates = daily["trade_date"].unique().sort().to_list()
    codes = profile["ts_code"].sort().to_list()
    date_index = {day: i for i, day in enumerate(dates)}
    code_index = {code: i for i, code in enumerate(codes)}
    sums = np.zeros((len(dates), len(codes)), dtype=np.float64)
    counts = np.zeros_like(sums)
    for day, code, value, count in daily.select(
        "trade_date", "ts_code", "lstm_market_increment__qlike__sum", "n").iter_rows():
        sums[date_index[day], code_index[code]] = value
        counts[date_index[day], code_index[code]] = count
    weights = build_bootstrap_weights(dates, 5, reps, 42)
    total = weights @ sums
    number = weights @ counts
    if np.any(number == 0):
        raise ValueError("contrast bootstrap sampled a stock without observations")
    draws = total / number
    point = sums.sum(axis=0) / counts.sum(axis=0)
    labels = {r["ts_code"]: r for r in profile.select("ts_code", "liquidity_group", "market").to_dicts()}
    contrasts = [
        ("liquidity_group", "高组（池内）", "低组（池内）"),
        ("market", "主板", "创业板"),
    ]
    out = []
    for dimension, left, right in contrasts:
        a = [code_index[c] for c in codes if labels[c][dimension] == left]
        b = [code_index[c] for c in codes if labels[c][dimension] == right]
        series = draws[:, a].mean(axis=1) - draws[:, b].mean(axis=1)
        low, high = np.quantile(series, [.025, .975])
        out.append({"comparison": "lstm_market_increment", "dimension": dimension,
                    "left": left, "right": right, "left_stocks": len(a), "right_stocks": len(b),
                    "difference": float(point[a].mean() - point[b].mean()),
                    "ci_low": float(low), "ci_high": float(high), "block_days": 5,
                    "reps": reps})
    return pl.DataFrame(out)


def figure_stock(stock: pl.DataFrame, out: Path) -> None:
    x = stock.sort("lstm_market_increment__qlike")
    values = x["lstm_market_increment__qlike"].to_numpy()
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.bar(np.arange(len(values)), values, color=np.where(values >= 0, "#138a75", "#c64b49"), width=.85)
    ax.axhline(0, color="#1d2935", lw=.8)
    ax.axhline(np.median(values), color="#284a7a", lw=1.2, linestyle="--", label="Median stock")
    ax.set(xlabel="Stocks sorted by paired improvement", ylabel="QLIKE improvement (Universal − Augmented)",
           title="30-minute LSTM market input: stock-level distribution")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "figure_01_stock_improvement.png", dpi=180)
    fig.savefig(out / "figure_01_stock_improvement.svg")
    plt.close(fig)


def figure_groups(ci: pl.DataFrame, out: Path) -> None:
    x = ci.filter((pl.col("block_days") == 5) & (pl.col("comparison") == "lstm_market_increment"))
    colors = {"all": "#143d59", "liquidity_group": "#138a75", "market": "#e69f32", "industry": "#9aa8b5"}
    for dims, filename, title in [
        (["all", "liquidity_group", "market"], "figure_02_group_improvement", "Market input effect by liquidity and board"),
        (["industry"], "figure_02b_industry_improvement", "Market input effect by static industry label"),
    ]:
        subset = x.filter(pl.col("dimension").is_in(dims)).sort("point_qlike_improvement", descending=True)
        rows = subset.to_dicts()
        fig, ax = plt.subplots(figsize=(10.5, max(4.5, .34 * len(rows))))
        for i, r in enumerate(rows):
            ax.plot([r["ci_low"], r["ci_high"]], [i, i], color=colors[r["dimension"]], lw=2)
            ax.plot(r["point_qlike_improvement"], i, "o", color=colors[r["dimension"]], ms=4)
        ax.axvline(0, color="#1d2935", lw=.8)
        ax.set_yticks(range(len(rows)), [f'{r["group"]}  (n={r["n_stocks"]})' for r in rows], fontsize=9)
        ax.invert_yaxis()
        ax.set(xlabel="QLIKE improvement; 5-day date-block 95% interval", title=title)
        fig.tight_layout()
        fig.savefig(out / f"{filename}.png", dpi=180)
        fig.savefig(out / f"{filename}.svg")
        plt.close(fig)


def figure_windows(window: pl.DataFrame, out: Path) -> None:
    x = window.filter((pl.col("comparison") == "lstm_market_increment") &
                      pl.col("dimension").is_in(["all", "liquidity_group", "market"]))
    groups = x.select("dimension", "group").unique().sort("dimension", "group").iter_rows()
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for dimension, group in groups:
        z = x.filter((pl.col("dimension") == dimension) & (pl.col("group") == group)).sort("window")
        ax.plot(z["window"].to_numpy(), z["qlike_improvement"].to_numpy(), marker="o",
                lw=2 if dimension == "all" else 1.3, label=group)
    ax.axhline(0, color="#1d2935", lw=.8)
    ax.set(xticks=list(range(5)), xlabel="Frozen test window (0–4)", ylabel="Stock-equal QLIKE improvement",
           title="Market input effect across test windows")
    ax.legend(ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "figure_03_window_consistency.png", dpi=180)
    fig.savefig(out / "figure_03_window_consistency.svg")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("artifacts/research_v3_author"))
    p.add_argument("--output", type=Path)
    p.add_argument("--bootstrap-reps", type=int, default=5000)
    args = p.parse_args()
    root = args.root
    output = args.output or root / "reports_current/sample_heterogeneity_30m"
    output.mkdir(parents=True, exist_ok=True)
    paths = manifest_prediction_paths(root)
    predictions = read_predictions(paths)
    first_test = predictions["trade_date"].min()
    members = pl.read_parquet(root / "reference/fixed_universe/members.parquet")
    instruments = pl.read_parquet(root / "reference/instruments.parquet")
    top100 = pl.read_parquet(root / "reference/fixed_universe/global_top100_audit.parquet")
    if members.height != 81 or top100.height != 100:
        raise ValueError("fixed-universe inventory changed")
    liquidity, interval_audit = historical_liquidity(root, members["ts_code"].to_list(), first_test)
    stock_quality, quality_rows = observation_quality(root, predictions)
    profile = (members.join(instruments.select("ts_code", "name", "industry", "market", "exchange", "list_date", "source"),
                            on="ts_code", validate="1:1")
               .join(liquidity, on="ts_code", validate="1:1")
               .join(stock_quality, on="ts_code", validate="1:1")
               .sort("ts_code"))
    if profile.height != 81 or profile["industry"].null_count() or profile["market"].null_count():
        raise ValueError("incomplete stock profile")
    profile.write_csv(output / "stock_profile.csv")
    top100 = top100.join(instruments.select("ts_code", "industry", "market"), on="ts_code", how="left", validate="1:1")
    top100.write_csv(output / "top100_selection.csv")
    composition = top100.group_by("selection_status", "market", "industry").agg(pl.len().alias("n_stocks"))
    composition.sort("selection_status", "market", "industry").write_csv(output / "selection_composition.csv")
    groups = profile.select("ts_code", "industry", "market", "liquidity_group")
    comparison_cols = [f"{c}__{metric}" for c in COMPARISONS for metric in ("qlike", "log_mse")]
    stock = predictions.group_by("ts_code").agg(pl.len().alias("n"), pl.col("trade_date").n_unique().alias("n_days"),
                                                pl.col(comparison_cols).mean()).join(groups, on="ts_code", validate="1:1")
    stock.sort("ts_code").write_csv(output / "stock_paired_improvement.csv")
    daily = predictions.group_by("trade_date", "ts_code").agg(
        pl.len().alias("n"), *[pl.col(c).sum().alias(c + "__sum") for c in comparison_cols])
    daily.sort("trade_date", "ts_code").write_parquet(output / "stock_day_paired_losses.parquet")
    window_stock = predictions.group_by("window", "ts_code").agg(
        pl.len().alias("n"), pl.col("trade_date").n_unique().alias("n_days"), pl.col(comparison_cols).mean())
    window_stock = window_stock.join(groups, on="ts_code", validate="m:1")
    window_stock.sort("window", "ts_code").write_csv(output / "stock_window_improvement.csv")
    window_rows = []
    for comparison in COMPARISONS:
        col = f"{comparison}__qlike"
        for dimension in ["all", "liquidity_group", "market", "industry"]:
            tmp = window_stock.with_columns(pl.lit("全部81股").alias("group")) if dimension == "all" else window_stock.with_columns(pl.col(dimension).alias("group"))
            rows = tmp.group_by("window", "group").agg(
                pl.len().alias("n_stocks"), pl.col("n").sum().alias("n_rows"),
                pl.col("n_days").max().alias("max_stock_days"), pl.col(col).mean().alias("qlike_improvement"))
            window_rows.append(rows.with_columns(pl.lit(comparison).alias("comparison"), pl.lit(dimension).alias("dimension")))
    windows = pl.concat(window_rows).sort("comparison", "dimension", "group", "window")
    windows.write_csv(output / "group_window_improvement.csv")
    ci = pl.concat([bootstrap_group_summary(daily, profile, c, b, args.bootstrap_reps)
                    for c in COMPARISONS for b in (1, 5, 10)])
    ci.sort("comparison", "dimension", "group", "block_days").write_csv(output / "group_improvement_ci.csv")
    contrast = bootstrap_exploratory_contrasts(daily, profile, args.bootstrap_reps)
    contrast.write_csv(output / "group_contrast_ci.csv")
    quality_rows = quality_rows.join(groups, on="ts_code", validate="m:1")
    observed_keys = quality_rows.filter(pl.col("target_is_observed")).select(KEYS)
    observed_scores = predictions.join(observed_keys, on=KEYS, how="inner", validate="1:1")
    observed_summary = observed_scores.group_by("ts_code").agg(pl.col(comparison_cols).mean())
    observed_summary.write_csv(output / "observed_target_stock_improvement.csv")
    observed_all = observed_summary.select(pl.col(comparison_cols).mean()).row(0, named=True)
    quality_counts = {"target_unobserved_rows": int((~quality_rows["target_is_observed"]).sum()),
                      "evaluated_rows": quality_rows.height,
                      "target_zero_rows_in_evaluated": int(quality_rows["target_zero_before_clip"].sum())}
    quality_rows.group_by("window", "industry").agg(
        pl.len().alias("n_rows"), pl.col("ts_code").n_unique().alias("n_stocks"),
        pl.col("target_is_observed").not_().mean().alias("target_unobserved_rate"),
        pl.col("target_zero_before_clip").mean().alias("target_zero_rate_in_evaluated"),
        pl.col("lstm_market_increment__qlike").mean().alias("row_weighted_qlike_improvement"),
    ).sort("window", "industry").write_csv(output / "industry_window_quality.csv")
    quality_rows.group_by("ts_code").agg(
        pl.len().alias("n_rows"),
        pl.col("lstm_market_increment__qlike").abs().quantile(.99).alias("abs_improvement_p99"),
        pl.col("lstm_market_increment__qlike").abs().max().alias("abs_improvement_max"),
    ).sort("ts_code").write_csv(output / "stock_tail_quality.csv")
    stock_main = stock.sort("ts_code")
    overall = stock_main["lstm_market_increment__qlike"].mean()
    leave_stock = stock_main.with_columns(
        ((overall * 81 - pl.col("lstm_market_increment__qlike")) / 80).alias("leave_one_stock_qlike_improvement"))
    leave_stock.select("ts_code", "industry", "lstm_market_increment__qlike", "leave_one_stock_qlike_improvement") \
        .sort("leave_one_stock_qlike_improvement").write_csv(output / "leave_one_stock.csv")
    leave_industry = (stock_main.group_by("industry").agg(
        pl.len().alias("n_stocks"), pl.col("lstm_market_increment__qlike").sum().alias("industry_sum"))
        .with_columns(((overall * 81 - pl.col("industry_sum")) / (81 - pl.col("n_stocks")))
                      .alias("leave_one_industry_qlike_improvement"))
        .sort("leave_one_industry_qlike_improvement"))
    leave_industry.write_csv(output / "leave_one_industry.csv")
    figure_stock(stock, output)
    figure_groups(ci, output)
    figure_windows(windows, output)
    input_hashes = {str(p): sha256(p) for p in [*paths.values(), root / "reference/fixed_universe/members.parquet",
                                                   root / "reference/fixed_universe/global_top100_audit.parquet",
                                                   root / "reference/instruments.parquet",
                                                   root / "observations_fixed81_zero_flags/horizon=30/manifest.json"]}
    metadata = {"protocol": "PROTOCOL.md", "script_sha256": sha256(Path(__file__)), "inputs_sha256": input_hashes,
                "interval_inventory": interval_audit, "prediction_rows": predictions.height, "stocks": 81,
                "test_dates": [str(first_test), str(predictions["trade_date"].max())],
                "comparison_definition": {k: {"baseline": v[0], "candidate": v[1]} for k, v in COMPARISONS.items()},
                "bootstrap": {"reps": args.bootstrap_reps, "block_days": [1, 5, 10], "seed": 42},
                "industry_source": "static instruments field; history not validated", "exploratory": True}
    (output / "manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    main_ci = ci.filter((pl.col("comparison") == "lstm_market_increment") & (pl.col("dimension") == "all") &
                        (pl.col("block_days") == 5)).row(0, named=True)
    positive = int((stock_main["lstm_market_increment__qlike"] > 0).sum())
    median = float(stock_main["lstm_market_increment__qlike"].median())
    window_main = windows.filter((pl.col("comparison") == "lstm_market_increment") & (pl.col("dimension") == "all"))
    text = ["# 固定81股样本构成与30分钟预测异质性", "",
            "状态：探索性分组分析；沿用原固定池、全样本截尾及原点与目标非零条件样本。", "",
            f"正式共同评价：{predictions.height:,} 条、81股、{predictions['trade_date'].n_unique()}个测试交易日；首次测试日 {first_test}。",
            f"静态行业 {profile['industry'].n_unique()} 类；主板 {(profile['market']=='主板').sum()} 股、创业板 {(profile['market']=='创业板').sum()} 股。",
            "", "## 主比较：LSTM 增加市场历史", "",
            f"股票等权 QLIKE 改善 {overall:+.6f}；5日日期块95%区间 [{main_ci['ci_low']:+.6f}, {main_ci['ci_high']:+.6f}]；{positive}/81 股改善。",
            f"逐股改善中位数 {median:+.6f}。排除原始未观测目标的现有预测键后，股票等权改善 {observed_all['lstm_market_increment__qlike']:+.6f}。",
            "正值表示 Augmented 优于 Universal。区间反映当前固定股票池的日期不确定性，不代表全部A股的抽样区间。",
            "", "## 预定分组", "",
            "| 分组 | 股票数 | 股票等权改善 | 5日块95%区间 |", "|---|---:|---:|---:|"]
    for row in ci.filter((pl.col("comparison") == "lstm_market_increment") & (pl.col("block_days") == 5) &
                         pl.col("dimension").is_in(["liquidity_group", "market"])) \
                 .sort("dimension", "group").to_dicts():
        text.append(f"| {row['group']} | {row['n_stocks']} | {row['point_qlike_improvement']:+.6f} | [{row['ci_low']:+.6f}, {row['ci_high']:+.6f}] |")
    text += ["", "现有细行业共27类，其中12类仅1股；全部行业的效应与区间见CSV及单独的行业图。",
             "看到组内结果后补充的两项探索性组间改善差，使用相同日期块直接计算：", "",
             "| 改善差 | 差值 | 5日块95%区间 |", "|---|---:|---:|"]
    for row in contrast.to_dicts():
        text.append(f"| {row['left']} − {row['right']} | {row['difference']:+.6f} | [{row['ci_low']:+.6f}, {row['ci_high']:+.6f}] |")
    text += ["", "行业细分的组间差异未做多重比较下的确认性检验。", "", "## 原始观测标记审计", "",
             f"现有评价键中，{quality_counts['target_unobserved_rows']:,}/{quality_counts['evaluated_rows']:,} 条目标原始未观测；目标零RV标记 {quality_counts['target_zero_rows_in_evaluated']:,} 条。",
             "目标零值为零是原协议依据未来目标非零筛选的结果，不说明测试期没有真实零RV。",
             "", "## 五个冻结窗口", "", "| 窗口 | 股票等权改善 | 股票数 | 评价笔数 |", "|---:|---:|---:|---:|"]
    for row in window_main.sort("window").to_dicts():
        text.append(f"| {row['window']} | {row['qlike_improvement']:+.6f} | {row['n_stocks']} | {row['n_rows']:,} |")
    text += ["", "## 解读边界", "",
             "行业标签为静态参考快照，当前没有历史分类生效日期。现有行业方案还同时改变了训练池与变量，不能从本分组图推断行业因子的增量价值。",
             "选股与截尾使用全样本信息；目标非零条件筛选使用事后标签。原始目标可观测性和真实零目标的评价需要后续时间口径对照。",
             "", "## 复算产物", "",
             "`stock_profile.csv`、`top100_selection.csv`、`selection_composition.csv`：样本画像。",
             "`stock_paired_improvement.csv`、`stock_window_improvement.csv`、`group_improvement_ci.csv`、`group_contrast_ci.csv`、`group_window_improvement.csv`：效应与分组。",
             "`stock_day_paired_losses.parquet`：日期块重采样的逐股票充分统计量。",
             "`industry_window_quality.csv`、`stock_tail_quality.csv`、`observed_target_stock_improvement.csv`、`leave_one_stock.csv`、`leave_one_industry.csv`：数据质量与集中度。",
             "`figure_01_stock_improvement`、`figure_02_group_improvement`、`figure_02b_industry_improvement`、`figure_03_window_consistency`：PNG和SVG图。",
             "计算入口：`scripts/report_fixed81_sample_heterogeneity.py`。输入哈希和统计参数记录在 `manifest.json`。"]
    (output / "REPORT.md").write_text("\n".join(text) + "\n")
    print(json.dumps({"output": str(output), "rows": predictions.height, "stocks_positive": positive,
                      "main_improvement": float(overall), "ci_5day": [main_ci["ci_low"], main_ci["ci_high"]]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
