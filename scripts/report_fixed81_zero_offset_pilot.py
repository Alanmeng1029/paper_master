"""Compare shifted-log LSTM pilot with frozen LSTM on identical raw RV targets."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from report_fixed81_sample_heterogeneity import KEYS, bootstrap_group_summary


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    root = Path("artifacts/research_v3_author")
    output = root / "causal_clip_offset_pilot_30m"
    source = root / "causal_clip_origin_only_inference_30m/scored_keys.parquet"
    baseline = pl.read_parquet(source).filter(pl.col("window") == 0).sort(KEYS)
    if baseline.height != 161_476:
        raise ValueError("frozen comparison set changed")
    paths = {scheme: output / "lstm_origin_only" / f"scheme={scheme}" / "predictions.parquet"
             for scheme in ("universal", "augmented")}
    frames = {scheme: pl.read_parquet(path).sort(KEYS) for scheme, path in paths.items()}
    common = frames["universal"].select(KEYS + ["target_trade_date", "window"])
    if common.height != 161_484 or not frames["augmented"].select(
            KEYS + ["target_trade_date", "window"]).equals(common):
        raise ValueError("offset-model test keys differ")
    base = baseline.select(KEYS + ["window", "in_old", "raw_target_rv", "universal__pred",
                                    "augmented__pred", "market_increment__improvement"])
    for scheme, frame in frames.items():
        base = base.join(frame.select(KEYS + ["prediction_log_rv"])
                         .rename({"prediction_log_rv": f"offset_{scheme}__pred"}),
                         on=KEYS, how="inner", validate="1:1")
        if base.height != baseline.height:
            raise ValueError(f"missing offset {scheme} predictions")
    offset = json.loads((output / "offset_manifest.json").read_text())["offset_rv"]
    y = base["raw_target_rv"].to_numpy()
    profile = pl.read_csv(root / "reports_current/sample_heterogeneity_30m/stock_profile.csv")
    rows = []
    scores = base
    baseline_scores = {}
    for scheme in ("universal", "augmented"):
        v = np.exp(base[f"{scheme}__pred"].to_numpy()) - 1e-16
        if not (np.isfinite(v).all() and (v > 0).all()):
            raise ValueError(f"invalid frozen {scheme} forecast")
        baseline_scores[scheme] = y / v + np.log(v)
    for floor_ratio in (1.0, .1):
        floor = offset * floor_ratio
        candidate_scores = {}
        for scheme in ("universal", "augmented"):
            shifted = np.exp(base[f"offset_{scheme}__pred"].to_numpy()) - offset
            if not np.isfinite(shifted).all():
                raise ValueError("nonfinite shifted forecast")
            variance = np.maximum(shifted, floor)
            candidate_scores[scheme] = y / variance + np.log(variance)
            rows.append({"floor_ratio": floor_ratio, "scheme": scheme,
                         "floor_rv": floor, "floored_keys": int((shifted < floor).sum()),
                         "max_score": float(candidate_scores[scheme].max()),
                         "median_score": float(np.median(candidate_scores[scheme]))})
        tag = "q01" if floor_ratio == 1.0 else "q01_div10"
        comparisons = {
            f"{tag}_market_increment": candidate_scores["universal"] - candidate_scores["augmented"],
            f"{tag}_vs_frozen_universal": baseline_scores["universal"] - candidate_scores["universal"],
            f"{tag}_vs_frozen_augmented": baseline_scores["augmented"] - candidate_scores["augmented"],
        }
        for name, values in comparisons.items():
            if not np.isfinite(values).all():
                raise ValueError(f"nonfinite comparison {name}")
            scores = scores.with_columns(pl.Series(name + "__improvement", values))
    pl.DataFrame(rows).sort("floor_ratio", "scheme").write_csv(output / "floor_diagnostics.csv")
    comparison_names = [column.removesuffix("__improvement") for column in scores.columns
                        if column.endswith("__improvement") and column != "market_increment__improvement"]
    daily = scores.group_by("trade_date", "ts_code").agg(
        pl.len().alias("n"),
        *[pl.col(name + "__improvement").sum().alias(name + "__qlike__sum")
          for name in comparison_names])
    ci = pl.concat([bootstrap_group_summary(daily, profile, name, 5, 5000)
                    for name in comparison_names])
    ci.sort("comparison", "dimension", "group").write_csv(output / "group_ci.csv")
    overall = ci.filter(pl.col("dimension") == "all").sort("comparison").to_dicts()
    subsets = []
    for label, part in (("old_common", scores.filter(pl.col("in_old"))),
                        ("new_zero_targets", scores.filter(~pl.col("in_old")))):
        for name in comparison_names:
            per_stock = part.group_by("ts_code").agg(pl.col(name + "__improvement").mean())
            subsets.append({"subset": label, "comparison": name, "keys": part.height,
                            "stocks_with_keys": per_stock.height,
                            "stock_equal_improvement": float(per_stock[name + "__improvement"].mean()),
                            "max_abs_key_improvement": float(part[name + "__improvement"].abs().max())})
    pl.DataFrame(subsets).sort("comparison", "subset").write_csv(output / "eligibility_split.csv")
    scores.select(KEYS + ["in_old", "raw_target_rv", *[name + "__improvement" for name in comparison_names]]) \
        .write_parquet(output / "scored_keys.parquet", compression="zstd")
    report = ["# 固定81股首窗口：训练期正RV分位偏移的零目标训练试产", "",
              f"首次测试前 643,017 个原始可观测正RV的1%分位为 {offset:.9g}，仅据首训练期确定。",
              "同一固定81股、同一训练期截尾。偏移方案改为 log(clipped RV+δ)，训练和验证只筛当前零原点，保留未来零目标；原冻结方案训练时同时筛目标零值。",
              f"共同原始可评分键 {base.height:,}；其中新增零目标 {int((~base['in_old']).sum()):,}。",
              "评分预测方差取 max(exp(预测log值)−δ, δ)；δ/10 为事先列出的正方差下界敏感性，均在相同原始RV上评分。", "",
              "| 比较 | 股票等权分数改善 | 5日块95%区间 |", "|---|---:|---:|"]
    for row in overall:
        report.append(f"| {row['comparison']} | {row['point_qlike_improvement']:+.6f} | [{row['ci_low']:+.6f}, {row['ci_high']:+.6f}] |")
    report += ["", "`*_market_increment` 为同方案 Universal 减 Augmented；`*_vs_frozen_*` 为冻结旧方案减偏移重训练方案。",
               "两套方案同时改变了零目标训练资格和log偏移，不能把差异单独归因于其中一项。",
               "预测方差触及下界的键数见 `floor_diagnostics.csv`；逐股/分组见 `group_ci.csv`，逐键审计见 `scored_keys.parquet`。",
               "这是首窗口试产；若下界触发集中或排序随下界变化，不能将它推广为正式五窗口协议。"]
    (output / "REPORT.md").write_text("\n".join(report) + "\n")
    (output / "score_manifest.json").write_text(json.dumps({
        "script_sha256": sha256(Path(__file__)),
        "offset_manifest_sha256": sha256(output / "offset_manifest.json"),
        "baseline_scored_keys_sha256": sha256(source),
        "prediction_sha256": {scheme: sha256(path) for scheme, path in paths.items()},
        "key_count": base.height, "positive_variance_floor_ratios": [1.0, .1],
        "bootstrap": {"block_days": 5, "reps": 5000, "seed": 42},
    }, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"offset_rv": offset, "keys": base.height, "overall": overall}, ensure_ascii=False))


if __name__ == "__main__":
    main()
