"""Separate the first-window offset change from zero-target training inclusion."""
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
    reference = pl.read_parquet(root / "causal_clip_origin_only_inference_30m/scored_keys.parquet") \
        .filter((pl.col("window") == 0) & pl.col("in_old")).sort(KEYS)
    if reference.height != 161_330:
        raise ValueError("frozen first-window common keys changed")
    data = reference.select(KEYS + ["raw_target_rv", "universal__pred", "augmented__pred"])
    sources = {
        "offset_only": output / "lstm_origin_and_target",
        "offset_and_zero": output / "lstm_origin_only",
    }
    hashes = {"reference": sha256(root / "causal_clip_origin_only_inference_30m/scored_keys.parquet")}
    for version, family in sources.items():
        for scheme in ("universal", "augmented"):
            path = family / f"scheme={scheme}/predictions.parquet"
            predictions = pl.read_parquet(path).sort(KEYS)
            if predictions.unique(KEYS).height != predictions.height:
                raise ValueError(f"duplicate {version} {scheme} keys")
            data = data.join(predictions.select(KEYS + ["prediction_log_rv"])
                             .rename({"prediction_log_rv": f"{version}_{scheme}__pred"}),
                             on=KEYS, how="inner", validate="1:1")
            if data.height != reference.height:
                raise ValueError(f"missing common {version} {scheme} prediction")
            hashes[str(path)] = sha256(path)
    offset = json.loads((output / "offset_manifest.json").read_text())["offset_rv"]
    y = data["raw_target_rv"].to_numpy()
    scores = {}
    for scheme in ("universal", "augmented"):
        variance = np.exp(data[f"{scheme}__pred"].to_numpy()) - 1e-16
        if not (np.isfinite(variance).all() and (variance > 0).all()):
            raise ValueError("invalid frozen forecast")
        scores[f"baseline_{scheme}"] = y / variance + np.log(variance)
    floor_rows = []
    for ratio in (1.0, .1):
        tag = "q01" if ratio == 1 else "q01_div10"
        for version in sources:
            for scheme in ("universal", "augmented"):
                unbounded = np.exp(data[f"{version}_{scheme}__pred"].to_numpy()) - offset
                if not np.isfinite(unbounded).all():
                    raise ValueError("nonfinite offset forecast")
                floor = offset * ratio
                variance = np.maximum(unbounded, floor)
                scores[f"{tag}_{version}_{scheme}"] = y / variance + np.log(variance)
                floor_rows.append({"floor_ratio": ratio, "version": version, "scheme": scheme,
                                   "floored_keys": int((unbounded < floor).sum()),
                                   "max_score": float(scores[f"{tag}_{version}_{scheme}"].max())})
    pl.DataFrame(floor_rows).sort("floor_ratio", "version", "scheme") \
        .write_csv(output / "design_floor_diagnostics.csv")
    comparisons = {"baseline_market_increment": scores["baseline_universal"] - scores["baseline_augmented"]}
    for tag in ("q01", "q01_div10"):
        old_u, old_a = scores[f"{tag}_offset_only_universal"], scores[f"{tag}_offset_only_augmented"]
        new_u, new_a = scores[f"{tag}_offset_and_zero_universal"], scores[f"{tag}_offset_and_zero_augmented"]
        old_market, new_market = old_u - old_a, new_u - new_a
        comparisons[f"{tag}_offset_only_market_increment"] = old_market
        comparisons[f"{tag}_offset_and_zero_market_increment"] = new_market
        comparisons[f"{tag}_offset_effect_on_market"] = old_market - comparisons["baseline_market_increment"]
        comparisons[f"{tag}_zero_training_effect_on_market"] = new_market - old_market
        comparisons[f"{tag}_offset_only_vs_baseline_universal"] = scores["baseline_universal"] - old_u
        comparisons[f"{tag}_offset_only_vs_baseline_augmented"] = scores["baseline_augmented"] - old_a
        comparisons[f"{tag}_zero_training_effect_universal"] = old_u - new_u
        comparisons[f"{tag}_zero_training_effect_augmented"] = old_a - new_a
    profile = pl.read_csv(root / "reports_current/sample_heterogeneity_30m/stock_profile.csv")
    result = data.select(KEYS)
    for name, value in comparisons.items():
        if not np.isfinite(value).all():
            raise ValueError(f"nonfinite {name}")
        result = result.with_columns(pl.Series(name + "__improvement", value))
    daily = result.group_by("trade_date", "ts_code").agg(
        pl.len().alias("n"), *[pl.col(name + "__improvement").sum()
                               .alias(name + "__qlike__sum") for name in comparisons])
    ci = pl.concat([bootstrap_group_summary(daily, profile, name, 5, 5000)
                    for name in comparisons])
    ci.sort("comparison", "dimension", "group").write_csv(output / "design_group_ci.csv")
    result.write_parquet(output / "design_scored_keys.parquet", compression="zstd")
    overall = ci.filter(pl.col("dimension") == "all").sort("comparison").to_dicts()
    report = ["# 首窗口零目标训练：偏移量与训练资格的分离对照", "",
              f"共同原始可观测目标 {data.height:,} 键；训练期正RV 1%分位偏移 δ={offset:.9g}。",
              "baseline：旧log(RV+1e−16)、训练排除目标零值；offset_only：仅换为log(RV+δ)，仍排除目标零值；offset_and_zero：同时采用δ与仅筛当前零原点的训练资格。",
              "三种方案沿用同一81股、同一窗口、同一LSTM架构、种子及训练预算，均在共同原始RV上评分。",
              "`*_market_increment` 是 Universal 减 Augmented；`*_effect_on_market` 是两种口径的市场增量差。", "",
              "| 比较 | 股票等权改善或差 | 5日块95%区间 |", "|---|---:|---:|"]
    for row in overall:
        report.append(f"| {row['comparison']} | {row['point_qlike_improvement']:+.6f} | [{row['ci_low']:+.6f}, {row['ci_high']:+.6f}] |")
    report += ["", "`q01` 使用正预测下界 δ；`q01_div10` 使用 δ/10。两种下界在实验前固定，均未按测试结果调参。",
               "直接纳入零目标而仍使用旧1e−16偏移的首窗口试产出现极端损失，仅作失败诊断，未纳入上表统计比较。",
               "`design_floor_diagnostics.csv` 显示下界触发和最大损失；逐股及分组区间见 `design_group_ci.csv`。",
               "即使偏移修正数值失稳，首窗口结果仍不能替代五窗口稳定性检验。"]
    (output / "DESIGN_REPORT.md").write_text("\n".join(report) + "\n")
    (output / "design_manifest.json").write_text(json.dumps({
        "script_sha256": sha256(Path(__file__)), "inputs_sha256": hashes,
        "offset_manifest_sha256": sha256(output / "offset_manifest.json"),
        "common_keys": data.height, "floor_ratios": [1.0, .1],
        "bootstrap": {"block_days": 5, "reps": 5000, "seed": 42},
    }, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"common_keys": data.height, "overall": overall}, ensure_ascii=False))


if __name__ == "__main__":
    main()
