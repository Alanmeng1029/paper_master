"""Paired raw-target comparison of two one-window pooled OLS universes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from audit_fixed81_30m_raw_targets import load_raw_intervals
from report_fixed81_sample_heterogeneity import KEYS, bootstrap_group_summary


PAIRS = {
    "fixed81_market_increment": ("fixed81_universal", "fixed81_augmented"),
    "pretest88_market_increment": ("pretest88_universal", "pretest88_augmented"),
    "pretest88_vs_fixed81_universal": ("fixed81_universal", "pretest88_universal"),
    "pretest88_vs_fixed81_augmented": ("fixed81_augmented", "pretest88_augmented"),
}


def main() -> None:
    root = Path("artifacts/research_v3_author")
    project = root / "reports_current/pretest_universe_2022"
    fixed_root = root / "causal_clip_pilot_30m/experiments/horizon=30/model=ols"
    pretest_root = project / "experiments/horizon=30/model=ols"
    selected = set(pl.read_csv(project / "selected_members.csv")["ts_code"].to_list())
    fixed = set(pl.read_parquet(root / "reference/fixed_universe/members.parquet")["ts_code"].to_list())
    common_codes = sorted(selected & fixed)
    if len(common_codes) != 60:
        raise ValueError("pretest/fixed overlap changed")
    paths = {f"{pool}_{scheme}": base / f"scheme={scheme}/predictions.parquet"
             for pool, base in [("fixed81", fixed_root), ("pretest88", pretest_root)]
             for scheme in ["universal", "augmented"]}
    frames = {}
    for name, path in paths.items():
        frame = pl.read_parquet(path).filter(pl.col("ts_code").is_in(common_codes)).sort(KEYS)
        if frame.unique(KEYS).height != frame.height:
            raise ValueError(f"duplicate keys for {name}")
        frames[name] = frame
    base = frames["fixed81_universal"].select(KEYS + ["target_trade_date", "window"])
    if any(not d.select(KEYS + ["target_trade_date", "window"]).equals(base) for d in frames.values()):
        raise ValueError("two pool designs lack identical overlap-stock forecast keys")
    raw, raw_files = load_raw_intervals(root, base["trade_date"].min(),
                                        base["target_trade_date"].max(), common_codes)
    target = raw.select("trade_date", "ts_code", "session", "time_block", "rv_1m", "structural_complete") \
        .rename({"trade_date": "target_trade_date", "session": "target_session",
                 "time_block": "target_time_block", "rv_1m": "raw_target_rv"})
    obs = pl.read_parquet([root / "observations_fixed81_zero_flags/horizon=30" / f"stock={c}/observations.parquet"
                           for c in common_codes]).sort("ts_code", "trade_date", "slot")
    obs = obs.with_columns(
        pl.col("session").shift(-1).over("ts_code").alias("target_session"),
        pl.col("time_block").shift(-1).over("ts_code").alias("target_time_block"),
        pl.col("is_observed").shift(-1).over("ts_code").alias("target_is_observed"))
    scored = (base.join(obs.select(KEYS + ["target_session", "target_time_block", "target_is_observed"]),
                        on=KEYS, how="left", validate="1:1")
              .filter(pl.col("target_is_observed"))
              .join(target, on=["target_trade_date", "ts_code", "target_session", "target_time_block"],
                    how="left", validate="m:1"))
    if scored["raw_target_rv"].null_count() or not scored["structural_complete"].all():
        raise ValueError("common raw target unavailable")
    y = scored["raw_target_rv"].to_numpy()
    for name, frame in frames.items():
        scored = scored.join(frame.select(KEYS + ["prediction_log_rv"]).rename({"prediction_log_rv": name + "__pred"}),
                             on=KEYS, how="inner", validate="1:1")
        if len(y) != scored.height:
            raise ValueError("common raw-target key mismatch")
        v = np.exp(scored[name + "__pred"].to_numpy()) - 1e-16
        if not (np.isfinite(v).all() and (v > 0).all()):
            raise ValueError(f"invalid positive variance forecast for {name}")
        value = y / v + np.log(v)
        if not np.isfinite(value).all():
            raise ValueError(f"nonfinite raw score for {name}")
        scored = scored.with_columns(pl.Series(name + "__score", value))
    for label, (old, new) in PAIRS.items():
        scored = scored.with_columns((pl.col(old + "__score") - pl.col(new + "__score"))
                                     .alias(label + "__improvement"))
    profile = (pl.read_csv(root / "reports_current/sample_heterogeneity_30m/stock_profile.csv")
               .filter(pl.col("ts_code").is_in(common_codes)))
    if profile.height != 60:
        raise ValueError("overlap profile incomplete")
    cols = [label + "__improvement" for label in PAIRS]
    by_stock = (scored.group_by("ts_code").agg(pl.len().alias("n"), pl.col(cols).mean())
                .join(profile.select("ts_code", "industry", "market", "liquidity_group"),
                      on="ts_code", validate="1:1"))
    by_stock.sort("ts_code").write_csv(project / "overlap_stock_comparison.csv")
    daily = scored.group_by("trade_date", "ts_code").agg(
        pl.len().alias("n"), *[pl.col(label + "__improvement").sum().alias(label + "__qlike__sum") for label in PAIRS])
    daily.sort("trade_date", "ts_code").write_parquet(project / "overlap_stock_day_comparison.parquet")
    ci = pl.concat([bootstrap_group_summary(daily, profile, label, 5, 5000) for label in PAIRS])
    ci = ci.rename({"point_qlike_improvement": "point_raw_score_improvement"})
    ci.sort("comparison", "dimension", "group").write_csv(project / "overlap_group_ci.csv")
    overall = ci.filter(pl.col("dimension") == "all").sort("comparison").to_dicts()
    report = ["# 历史选池与原固定池：首窗口同键预测对照", "",
              f"两池重合60股；四种OLS预测有{base.height:,}个共同原点键，其中{scored.height:,}个目标原始可观测。",
              "各比较使用同一60股、同一日期/时段和未截尾原始RV评分。正值表示右侧新方案的损失较低。",
              "", "| 比较 | 股票等权Gaussian分数改善 | 5日日期块95%区间 |", "|---|---:|---:|"]
    for row in overall:
        report.append(f"| {row['comparison']} | {row['point_raw_score_improvement']:+.6f} | [{row['ci_low']:+.6f}, {row['ci_high']:+.6f}] |")
    report += ["", "`fixed81_market_increment` 与 `pretest88_market_increment` 是各池内部市场信息增量；`pretest88_vs_fixed81_*` 是同方案两池设计的预测差。",
               "两池设计差同时含共享训练样本与市场因子成分变化，不能单独解释成未来选股信息的纯因果效应。",
               "新池另外28只股票不进入本表；对其完整评价和零目标资格需另设可评分覆盖率。此对照也只运行首个窗口、OLS两方案。",
               "", "逐股、分组与日期材料：`overlap_stock_comparison.csv`、`overlap_group_ci.csv`、`overlap_stock_day_comparison.parquet`。"]
    (project / "PREDICTION_REPORT.md").write_text("\n".join(report) + "\n")
    manifest = {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "input_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths.values()},
                "common_stocks": 60, "common_origin_keys": base.height,
                "raw_observed_target_keys": scored.height, "raw_interval_files": raw_files,
                "bootstrap": {"block_days": 5, "reps": 5000, "seed": 42}}
    (project / "prediction_comparison_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"common_stocks": 60, "common_keys": base.height,
                      "raw_scored_keys": scored.height, "overall": overall}, ensure_ascii=False))


if __name__ == "__main__":
    main()
