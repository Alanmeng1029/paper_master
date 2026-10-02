"""Evaluate first-window OLS with forecast eligibility independent of future RV."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from audit_fixed81_30m_raw_targets import load_raw_intervals
from report_fixed81_sample_heterogeneity import KEYS, bootstrap_group_summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=["retain", "origin-only"], default="retain")
    parser.add_argument("--model", choices=["ols", "lstm"], default="ols")
    args = parser.parse_args()
    if args.model == "lstm" and args.policy != "origin-only":
        raise ValueError("LSTM retain pilot was not trained")
    prefix = ("retain" if args.policy == "retain" else "origin_only") + "_" + args.model
    expected_rows = 162_000 if args.policy == "retain" else 161_484
    root = Path("artifacts/research_v3_author")
    out = root / "causal_clip_pilot_30m"
    if args.model == "ols":
        old = out / "experiments/horizon=30/model=ols"
        new = out / ("experiments_retain" if args.policy == "retain" else "experiments_origin_only") / "horizon=30/model=ols"
    else:
        old = out / "lstm_matched"
        new = out / "lstm_origin_only"
    paths = {f"{name}_{scheme}": path / f"scheme={scheme}/predictions.parquet"
             for name, path in (("old", old), ("retain", new))
             for scheme in ("universal", "augmented")}
    frames = {name: pl.read_parquet(path).sort(KEYS) for name, path in paths.items()}
    old_keys = frames["old_universal"].select(KEYS)
    base = frames["retain_universal"].select(KEYS + ["target_trade_date", "window"])
    if base.height != expected_rows or frames["retain_augmented"].select(
            KEYS + ["target_trade_date", "window"]).equals(base) is False:
        raise ValueError("first-window prediction grid differs from expected policy count")
    if any(frame.unique(KEYS).height != frame.height for frame in frames.values()):
        raise ValueError("duplicate prediction keys")
    if not frames["old_augmented"].select(KEYS + ["target_trade_date", "window"]).equals(
            frames["old_universal"].select(KEYS + ["target_trade_date", "window"])):
        raise ValueError("old OLS schemes differ in keys")
    if old_keys.join(base.select(KEYS), on=KEYS, how="anti").height:
        raise ValueError("retained policy dropped an old forecast key")
    obs = pl.read_parquet(sorted((root / "observations_fixed81_zero_flags/horizon=30")
                                 .glob("stock=*/observations.parquet"))).sort("ts_code", "trade_date", "slot")
    obs = obs.with_columns(
        pl.col("session").shift(-1).over("ts_code").alias("target_session"),
        pl.col("time_block").shift(-1).over("ts_code").alias("target_time_block"),
        pl.col("is_observed").shift(-1).over("ts_code").alias("target_is_observed"),
        pl.col("rv_zero_before_clip").shift(-1).over("ts_code").alias("target_zero_flag"))
    raw, raw_files = load_raw_intervals(root, base["trade_date"].min(),
                                        base["target_trade_date"].max(),
                                        base["ts_code"].unique().to_list())
    target = raw.select("trade_date", "ts_code", "session", "time_block", "rv_1m", "structural_complete") \
        .rename({"trade_date": "target_trade_date", "session": "target_session",
                 "time_block": "target_time_block", "rv_1m": "raw_target_rv"})
    grid = base.join(obs.select(KEYS + ["target_session", "target_time_block", "target_is_observed",
                                        "rv_zero_before_clip", "target_zero_flag"]),
                     on=KEYS, how="left", validate="1:1") \
        .join(old_keys.with_columns(pl.lit(True).alias("in_old")), on=KEYS, how="left", validate="1:1") \
        .with_columns(pl.col("in_old").fill_null(False))
    observed = grid.filter(pl.col("target_is_observed")).join(
        target, on=["target_trade_date", "ts_code", "target_session", "target_time_block"],
        how="left", validate="m:1")
    if observed["raw_target_rv"].null_count() or not observed["structural_complete"].all():
        raise ValueError("raw target missing")
    y = observed["raw_target_rv"].to_numpy()
    for scheme in ("universal", "augmented"):
        name = "retain_" + scheme
        observed = observed.join(frames[name].select(KEYS + ["prediction_log_rv"])
                                 .rename({"prediction_log_rv": name + "__pred"}),
                                 on=KEYS, how="inner", validate="1:1")
        forecast = np.exp(observed[name + "__pred"].to_numpy()) - 1e-16
        if observed.height != len(y) or not (np.isfinite(forecast).all() and (forecast > 0).all()):
            raise ValueError(f"invalid {name} forecast")
        observed = observed.with_columns(pl.Series(name + "__score", y / forecast + np.log(forecast)))
    observed = observed.with_columns(
        (pl.col("retain_universal__score") - pl.col("retain_augmented__score"))
        .alias("market_increment__improvement"))
    observed.select(KEYS + ["target_trade_date", "in_old", "raw_target_rv", "rv_zero_before_clip",
                            "target_zero_flag", "retain_universal__pred", "retain_augmented__pred",
                            "retain_universal__score", "retain_augmented__score",
                            "market_increment__improvement"]) \
        .write_parquet(out / f"{prefix}_scored_keys.parquet", compression="zstd")
    profile = pl.read_csv(root / "reports_current/sample_heterogeneity_30m/stock_profile.csv")
    daily = observed.group_by("trade_date", "ts_code").agg(
        pl.len().alias("n"), pl.col("market_increment__improvement").sum()
        .alias("market_increment__qlike__sum"))
    ci = bootstrap_group_summary(daily, profile, "market_increment", 5, 5000)
    ci.sort("dimension", "group").write_csv(out / f"{prefix}_group_ci.csv")
    overall = ci.filter(pl.col("dimension") == "all").row(0, named=True)
    old_observed = observed.filter(pl.col("in_old"))
    added_observed = observed.filter(~pl.col("in_old"))
    groups = []
    for label, frame in (("old_common", old_observed), ("newly_included", added_observed)):
        stock = frame.group_by("ts_code").agg(pl.col("market_increment__improvement").mean())
        groups.append({"subset": label, "keys": frame.height, "stocks_with_keys": stock.height,
                       "stock_equal_improvement": float(stock["market_increment__improvement"].mean()),
                       "raw_zero_targets": int((frame["raw_target_rv"] == 0).sum()),
                       "origin_zero_flags": int(frame["rv_zero_before_clip"].sum())})
    pl.DataFrame(groups).write_csv(out / f"{prefix}_eligibility_split.csv")
    counts = {"full_grid": base.height, "raw_observed": observed.height,
              "new_keys": base.height - old_keys.height,
              "new_raw_observed": added_observed.height,
              "new_raw_zero_targets": groups[1]["raw_zero_targets"],
              "unobserved_targets": base.height - observed.height}
    policy_description = ("既有 `retain` 策略不读取任何零值标记" if args.policy == "retain" else
                          "`origin-only` 策略只读取当前原点的零值标记，保留未来零目标")
    report = [f"# 固定81股首窗口{args.model.upper()}：未来目标零值不参与预测资格", "",
              f"使用训练期截尾的同一81股观测；Rust {policy_description}。",
              f"完整测试网格 {base.height:,} 键，原始目标可观测 {observed.height:,} 键；比旧 `origin-and-target` 策略新增 {counts['new_keys']:,} 个预测键，其中 {added_observed.height:,} 个可用原始RV评分。",
              f"新增可评分键中，原始零目标 {groups[1]['raw_zero_targets']:,} 个，原点零标记 {groups[1]['origin_zero_flags']:,} 个。",
              f"全可评分集合市场信息增量 {overall['point_qlike_improvement']:+.6f}，5日日期块95%区间 [{overall['ci_low']:+.6f}, {overall['ci_high']:+.6f}]。",
              f"分组和新增/既有键点估计见 `{prefix}_group_ci.csv` 与 `{prefix}_eligibility_split.csv`。",
              f"这个对照同时改变了训练和验证资格，仅覆盖首窗口{args.model.upper()}；训练标签仍对原始缺失目标使用前值填充，固定股票池仍由全期信息选定。"]
    if args.policy == "retain":
        max_abs = float(added_observed["market_increment__improvement"].abs().max())
        report += [f"`retain` 同时纳入已知零原点；新增键的最大绝对配对分数差为 {max_abs:.3e}。",
                   "这些极端值来自零原点后的正RV目标，使合并均值不能解释为稳定预测收益。此运行仅用于诊断资格规则，不作论文主结果。"]
    if args.model == "lstm":
        max_abs = float(old_observed["market_increment__improvement"].abs().max())
        report += [f"原有非零目标键的最大绝对配对分数差达到 {max_abs:.3e}。",
                   "将零目标直接纳入训练使少数预测方差极小，合并均值由尾部记录主导。此运行仅用于诊断零目标训练方式，不作论文主结果。"]
    (out / f"{prefix.upper()}_REPORT.md").write_text("\n".join(report) + "\n")
    (out / f"{prefix}_manifest.json").write_text(json.dumps({
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "policy": args.policy,
        "model": args.model,
        "prediction_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest()
                              for name, path in paths.items()},
        "counts": counts, "raw_interval_files": raw_files,
        "bootstrap": {"block_days": 5, "reps": 5000, "seed": 42},
    }, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"counts": counts, "overall": overall}, ensure_ascii=False))


if __name__ == "__main__":
    main()
