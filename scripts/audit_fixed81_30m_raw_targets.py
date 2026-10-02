"""Audit test-grid eligibility and re-score frozen forecasts on raw observed RV."""
from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from report_fixed81_sample_heterogeneity import (
    COMPARISONS, KEYS, NAMES, bootstrap_exploratory_contrasts,
    bootstrap_group_summary, manifest_prediction_paths, read_predictions,
)


def load_observation_grid(root: Path, first_test: date, last_test: date) -> pl.DataFrame:
    files = sorted((root / "observations_fixed81_zero_flags/horizon=30").glob("stock=*/observations.parquet"))
    if len(files) != 81:
        raise ValueError("fixed81 observation inventory changed")
    all_observations = pl.read_parquet(files).sort("ts_code", "trade_date", "slot")
    return (all_observations
            .with_columns(
                pl.col("trade_date").shift(-1).over("ts_code").alias("target_trade_date"),
                pl.col("session").shift(-1).over("ts_code").alias("target_session"),
                pl.col("time_block").shift(-1).over("ts_code").alias("target_time_block"),
                pl.col("is_observed").shift(-1).over("ts_code").alias("target_is_observed"),
                pl.col("rv_zero_before_clip").shift(-1).over("ts_code").alias("target_zero_before_clip"))
            .filter(pl.col("trade_date").is_between(first_test, last_test) &
                    pl.col("target_trade_date").is_not_null())
            .select(KEYS + ["target_trade_date", "target_session", "target_time_block",
                            "is_observed", "rv_zero_before_clip", "target_is_observed",
                            "target_zero_before_clip"]))


def load_raw_intervals(root: Path, first_test: date, last_test: date, codes: list[str]) -> tuple[pl.DataFrame, int]:
    paths = sorted(p for p in (root / "intervals").glob("year=*/trade_date=*/intervals.parquet")
                   if first_test <= date.fromisoformat(p.parent.name.removeprefix("trade_date=")) <= last_test)
    if not paths:
        raise FileNotFoundError("test period raw intervals absent")
    raw = (pl.scan_parquet(paths, hive_partitioning=False)
           .filter((pl.col("horizon_minutes") == 30) & pl.col("ts_code").is_in(codes))
           .select("trade_date", "ts_code", "session", "time_block", "rv_1m", "structural_complete")
           .collect(engine="streaming"))
    if raw.unique(["trade_date", "ts_code", "session", "time_block"]).height != raw.height:
        raise ValueError("raw interval target keys not unique")
    return raw, len(paths)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("artifacts/research_v3_author"))
    p.add_argument("--output", type=Path)
    p.add_argument("--bootstrap-reps", type=int, default=5000)
    args = p.parse_args()
    root = args.root
    out = args.output or root / "reports_current/raw_target_audit_30m"
    out.mkdir(parents=True, exist_ok=True)
    paths = manifest_prediction_paths(root)
    formal = read_predictions(paths)
    first_test, last_test = formal["trade_date"].min(), formal["trade_date"].max()
    grid = load_observation_grid(root, first_test, last_test)
    if grid.unique(KEYS).height != grid.height:
        raise ValueError("candidate test origin keys not unique")
    marked = grid.join(formal.select(KEYS).with_columns(pl.lit(True).alias("has_formal_prediction")),
                       on=KEYS, how="left", validate="1:1")
    if int(marked["has_formal_prediction"].sum()) != formal.height:
        raise ValueError("some formal prediction keys are outside candidate test grid")
    marked = marked.with_columns(pl.col("has_formal_prediction").fill_null(False))
    qualification = marked.group_by("has_formal_prediction", "is_observed", "rv_zero_before_clip",
                                    "target_is_observed", "target_zero_before_clip").agg(pl.len().alias("rows"))
    qualification.sort("has_formal_prediction", "is_observed", "rv_zero_before_clip",
                       "target_is_observed", "target_zero_before_clip").write_csv(out / "test_grid_eligibility.csv")
    raw, raw_files = load_raw_intervals(root, first_test, last_test, grid["ts_code"].unique().to_list())
    evaluated = marked.filter(pl.col("has_formal_prediction")).drop("has_formal_prediction")
    target = raw.rename({"trade_date": "target_trade_date", "session": "target_session",
                         "time_block": "target_time_block", "rv_1m": "raw_target_rv",
                         "structural_complete": "raw_target_structural_complete"})
    evaluated = evaluated.join(target, on=["ts_code", "target_trade_date", "target_session", "target_time_block"],
                               how="left", validate="m:1")
    if evaluated.height != formal.height:
        raise ValueError("raw target join changed formal prediction count")
    valid = evaluated.filter(pl.col("target_is_observed"))
    if valid["raw_target_rv"].null_count() or not valid["raw_target_structural_complete"].all():
        raise ValueError("observed target lacks structurally complete raw interval")
    if not valid["raw_target_rv"].is_finite().all() or (valid["raw_target_rv"] < 0).any():
        raise ValueError("invalid raw realized variance")
    valid = valid.join(formal, on=KEYS + ["target_trade_date"], how="inner", validate="1:1")
    if valid.height != int(evaluated["target_is_observed"].sum()):
        raise ValueError("raw valid target keys do not match formal forecast keys")
    target_values = valid["raw_target_rv"].to_numpy()
    for name in NAMES:
        pred = pl.read_parquet(paths[name], columns=KEYS + ["prediction_log_rv"])
        pred = pred.rename({"prediction_log_rv": name + "__prediction_log_rv"})
        valid = valid.join(pred, on=KEYS, how="inner", validate="1:1")
        if valid.height != len(target_values):
            raise ValueError(f"forecast keys missing for {name}")
        v_hat = np.exp(valid[name + "__prediction_log_rv"].to_numpy()) - 1e-16
        if not (np.isfinite(v_hat).all() and (v_hat > 0).all()):
            raise ValueError(f"nonpositive implied raw forecast for {name}")
        score = target_values / v_hat + np.log(v_hat)
        if not np.isfinite(score).all():
            raise ValueError(f"nonfinite Gaussian score for {name}")
        valid = valid.with_columns(pl.Series(name + "__raw_gaussian_score", score))
    for label, (baseline, candidate) in COMPARISONS.items():
        valid = valid.with_columns(
            (pl.col(baseline + "__raw_gaussian_score") - pl.col(candidate + "__raw_gaussian_score"))
            .alias(label + "__raw_improvement"))
    profile = pl.read_csv(root / "reports_current/sample_heterogeneity_30m/stock_profile.csv")
    cols = [label + "__raw_improvement" for label in COMPARISONS]
    by_stock = (valid.group_by("ts_code").agg(
        pl.len().alias("n"), pl.col("trade_date").n_unique().alias("n_days"), pl.col(cols).mean(),
        pl.col("raw_target_rv").eq(0).sum().alias("raw_zero_targets"))
        .join(profile.select("ts_code", "industry", "market", "liquidity_group"), on="ts_code", validate="1:1"))
    by_stock.sort("ts_code").write_csv(out / "stock_raw_target_improvement.csv")
    daily = valid.group_by("trade_date", "ts_code").agg(
        pl.len().alias("n"), *[pl.col(label + "__raw_improvement").sum().alias(label + "__qlike__sum")
                                 for label in COMPARISONS])
    daily.sort("trade_date", "ts_code").write_parquet(out / "stock_day_raw_target_improvement.parquet")
    ci = pl.concat([bootstrap_group_summary(daily, profile, label, 5, args.bootstrap_reps)
                    for label in COMPARISONS])
    ci = ci.rename({"point_qlike_improvement": "point_raw_score_improvement"})
    ci.sort("comparison", "dimension", "group").write_csv(out / "group_raw_target_ci.csv")
    contrast = bootstrap_exploratory_contrasts(daily, profile, args.bootstrap_reps)
    contrast.write_csv(out / "group_raw_contrast_ci.csv")
    counts = {
        "candidate_test_origins": grid.height,
        "formal_prediction_rows": formal.height,
        "excluded_origins": grid.height - formal.height,
        "excluded_target_zero": int(marked.filter(~pl.col("has_formal_prediction") & pl.col("target_zero_before_clip")).height),
        "excluded_origin_zero": int(marked.filter(~pl.col("has_formal_prediction") & pl.col("rv_zero_before_clip")).height),
        "formal_unobserved_targets": int(evaluated.filter(~pl.col("target_is_observed")).height),
        "raw_scored_rows": valid.height,
        "raw_zero_targets_in_formal_predictions": int((valid["raw_target_rv"] == 0).sum()),
        "raw_interval_files": raw_files,
    }
    (out / "counts.json").write_text(json.dumps(counts, ensure_ascii=False, indent=2) + "\n")
    main_ci = ci.filter((pl.col("comparison") == "lstm_market_increment") &
                        (pl.col("dimension") == "all")).row(0, named=True)
    native_mean = valid.group_by("ts_code").agg(pl.col("lstm_market_increment__qlike").mean()) \
        ["lstm_market_increment__qlike"].mean()
    raw_mean = by_stock["lstm_market_increment__raw_improvement"].mean()
    report = ["# 30分钟原始目标与评价资格审计", "",
              f"候选测试原点 {grid.height:,}；正式预测 {formal.height:,}；未纳入 {counts['excluded_origins']:,}。",
              f"未纳入原点中目标零RV {counts['excluded_target_zero']:,}，原点零RV {counts['excluded_origin_zero']:,}（两者可能重叠）。",
              f"正式预测里有 {counts['formal_unobserved_targets']:,} 个原始未观测目标；以原始可观测目标评分 {valid.height:,} 笔。",
              "", "## 同一批已有预测的目标口径对照", "",
              f"在这批可观测目标键上，原变换标签下的 LSTM 市场增量 QLIKE 改善 {native_mean:+.6f}。",
              f"以未截尾原始RV计算 Gaussian 分数，股票等权配对改善 {raw_mean:+.6f}；5日日期块95%区间 [{main_ci['ci_low']:+.6f}, {main_ci['ci_high']:+.6f}]。",
              "两种绝对分数的零点不同；仅解释同键的模型配对差。新分数未覆盖原正式预测缺失的零目标原点，也未修正训练期截尾和全期选股。",
              "", "## 复算文件", "",
              "`test_grid_eligibility.csv`：原点和目标的零值、原始观测标记及入选状态。",
              "`stock_raw_target_improvement.csv`、`group_raw_target_ci.csv`、`group_raw_contrast_ci.csv`：逐股、分组和事后探索的组间原始目标配对效果。",
              "`stock_day_raw_target_improvement.parquet`：日期块复算材料。`counts.json`：资格覆盖核对。"]
    (out / "REPORT.md").write_text("\n".join(report) + "\n")
    manifest = {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "protocol": "PROTOCOL.md", "test_dates": [str(first_test), str(last_test)],
                "prediction_manifest": str(root / "reports_current/horizon=30/manifest.json"),
                "interval_files": raw_files, "bootstrap": {"block_days": 5, "reps": args.bootstrap_reps, "seed": 42},
                "exploratory": True}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({**counts, "raw_lstm_improvement": raw_mean,
                      "raw_lstm_ci": [main_ci["ci_low"], main_ci["ci_high"]]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
