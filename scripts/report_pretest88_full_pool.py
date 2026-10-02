"""Score the first-window historical 88-stock OLS pool on all selected stocks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from audit_fixed81_30m_raw_targets import load_raw_intervals
from report_fixed81_sample_heterogeneity import KEYS, bootstrap_group_summary


def main() -> None:
    root = Path("artifacts/research_v3_author")
    project = root / "reports_current/pretest_universe_2022"
    run = project / "experiments/horizon=30/model=ols"
    paths = {scheme: run / f"scheme={scheme}/predictions.parquet"
             for scheme in ("universal", "augmented")}
    frames = {scheme: pl.read_parquet(path).sort(KEYS) for scheme, path in paths.items()}
    base = frames["universal"].select(KEYS + ["target_trade_date", "window"])
    if any(frame.unique(KEYS).height != frame.height or
           not frame.select(KEYS + ["target_trade_date", "window"]).equals(base)
           for frame in frames.values()):
        raise ValueError("two historical-pool predictions have different or duplicate keys")
    members = pl.read_csv(project / "selected_members.csv").sort("pretest_rank")
    if members.height != 88 or base["ts_code"].n_unique() != 88:
        raise ValueError("historical-pool membership changed")
    codes = members["ts_code"].to_list()
    raw, raw_files = load_raw_intervals(root, base["trade_date"].min(),
                                        base["target_trade_date"].max(), codes)
    target = raw.select("trade_date", "ts_code", "session", "time_block", "rv_1m", "structural_complete") \
        .rename({"trade_date": "target_trade_date", "session": "target_session",
                 "time_block": "target_time_block", "rv_1m": "raw_target_rv"})
    observations = pl.read_parquet([
        project / "observations/horizon=30" / f"stock={code}/observations.parquet" for code in codes
    ]).sort("ts_code", "trade_date", "slot")
    observations = observations.with_columns(
        pl.col("session").shift(-1).over("ts_code").alias("target_session"),
        pl.col("time_block").shift(-1).over("ts_code").alias("target_time_block"),
        pl.col("is_observed").shift(-1).over("ts_code").alias("target_is_observed"))
    grid = base.join(observations.select(KEYS + ["target_session", "target_time_block", "target_is_observed"]),
                     on=KEYS, how="left", validate="1:1")
    observed = grid.filter(pl.col("target_is_observed")).join(
        target, on=["target_trade_date", "ts_code", "target_session", "target_time_block"],
        how="left", validate="m:1")
    if observed["raw_target_rv"].null_count() or not observed["structural_complete"].all():
        raise ValueError("raw target missing from historical-pool evaluation")
    y = observed["raw_target_rv"].to_numpy()
    for scheme, frame in frames.items():
        observed = observed.join(frame.select(KEYS + ["prediction_log_rv"])
                                 .rename({"prediction_log_rv": f"{scheme}_prediction"}),
                                 on=KEYS, how="inner", validate="1:1")
        if observed.height != len(y):
            raise ValueError(f"missing {scheme} predictions")
        forecast = np.exp(observed[f"{scheme}_prediction"].to_numpy()) - 1e-16
        if not (np.isfinite(forecast).all() and (forecast > 0).all()):
            raise ValueError(f"invalid {scheme} forecast")
        observed = observed.with_columns(pl.Series(f"{scheme}_score", y / forecast + np.log(forecast)))
    observed = observed.with_columns((pl.col("universal_score") - pl.col("augmented_score"))
                                     .alias("market_increment__improvement"))
    profile = members.with_columns(
        pl.when(pl.col("pretest_rank") <= 29).then(pl.lit("高组（池内）"))
        .when(pl.col("pretest_rank") <= 59).then(pl.lit("中组（池内）"))
        .otherwise(pl.lit("低组（池内）")).alias("liquidity_group"))
    if profile.select("industry", "market").null_count().sum_horizontal().sum() != 0:
        raise ValueError("static profile tags missing")
    stock = observed.group_by("ts_code").agg(
        pl.len().alias("n"), pl.col("market_increment__improvement").mean()) \
        .join(profile.select("ts_code", "industry", "market", "liquidity_group", "in_original_fixed81"),
              on="ts_code", validate="1:1")
    stock.sort("ts_code").write_csv(project / "full88_stock_market_increment.csv")
    daily = observed.group_by("trade_date", "ts_code").agg(
        pl.len().alias("n"), pl.col("market_increment__improvement").sum()
        .alias("market_increment__qlike__sum"))
    daily.sort("trade_date", "ts_code").write_parquet(project / "full88_stock_day_scores.parquet")
    ci = bootstrap_group_summary(daily, profile, "market_increment", 5, 5000)
    ci.sort("dimension", "group").write_csv(project / "full88_group_ci.csv")
    overall = ci.filter(pl.col("dimension") == "all").row(0, named=True)
    subsets = []
    for name, subset in stock.partition_by("in_original_fixed81", as_dict=True).items():
        subsets.append({"subset": "original_overlap" if name[0] else "pretest_only",
                        "n_stocks": subset.height,
                        "stock_equal_improvement": float(subset["market_increment__improvement"].mean()),
                        "positive_stocks": int((subset["market_increment__improvement"] > 0).sum())})
    pl.DataFrame(subsets).write_csv(project / "full88_overlap_split.csv")
    report = ["# 历史选池88股首窗口OLS完整评价", "",
              f"两方案共同预测键 {base.height:,}；原始可观测目标 {observed.height:,}；88股全部进入统计。",
              "原始未截尾RV统一评分；改善为 Universal 减 Augmented，正数表示市场信息方案较好。",
              f"股票等权改善 {overall['point_qlike_improvement']:+.6f}；5日日期块95%区间 "
              f"[{overall['ci_low']:+.6f}, {overall['ci_high']:+.6f}]。", "",
              "| 子集 | 股票数 | 股票等权改善 | 正向股票 |", "|---|---:|---:|---:|"]
    for row in subsets:
        report.append(f"| {row['subset']} | {row['n_stocks']} | {row['stock_equal_improvement']:+.6f} | {row['positive_stocks']} |")
    report += ["", "子集点估计为描述性结果；两子集原始股票属性不同，不能把差别解释成选池规则的因果作用。",
               "该试产仅覆盖首窗口OLS，仍排除了未来目标零RV的预测键。"]
    (project / "FULL88_REPORT.md").write_text("\n".join(report) + "\n")
    (project / "full88_manifest.json").write_text(json.dumps({
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "prediction_sha256": {scheme: hashlib.sha256(path.read_bytes()).hexdigest()
                              for scheme, path in paths.items()},
        "common_keys": base.height, "raw_observed_keys": observed.height,
        "raw_interval_files": raw_files, "bootstrap": {"block_days": 5, "reps": 5000, "seed": 42},
    }, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"common_keys": base.height, "raw_observed": observed.height,
                      "overall": overall}, ensure_ascii=False))


if __name__ == "__main__":
    main()
