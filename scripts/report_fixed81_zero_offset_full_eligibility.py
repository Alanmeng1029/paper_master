"""Score five-window offset LSTM including future-zero targets on raw RV."""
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
    output = root / "causal_clip_offset_origin_only_inference_30m"
    baseline_path = root / "causal_clip_origin_only_inference_30m/scored_keys.parquet"
    baseline = pl.read_parquet(baseline_path).sort(KEYS)
    if baseline.height != 696_861:
        raise ValueError("frozen full-eligibility raw-target set changed")
    data = baseline.select(KEYS + ["window", "in_old", "raw_target_rv", "universal__pred", "augmented__pred"])
    paths = {}
    for scheme in ("universal", "augmented"):
        path = output / f"scheme={scheme}/predictions.parquet"
        predictions = pl.read_parquet(path).sort(KEYS)
        if predictions.height != 697_197 or predictions.unique(KEYS).height != predictions.height:
            raise ValueError(f"offset extended {scheme} prediction inventory changed")
        data = data.join(predictions.select(KEYS + ["prediction_log_rv"])
                         .rename({"prediction_log_rv": f"offset_{scheme}__pred"}),
                         on=KEYS, how="inner", validate="1:1")
        if data.height != baseline.height:
            raise ValueError(f"offset {scheme} missing raw-observed keys")
        paths[str(path)] = sha256(path)
    offsets = {}
    for window in range(5):
        family = "causal_clip_offset_pilot_30m" if window == 0 else f"causal_clip_offset_window_{window}"
        path = root / family / "offset_manifest.json"
        offsets[window] = json.loads(path.read_text())["offset_rv"]
        paths[str(path)] = sha256(path)
    delta = np.asarray([offsets[w] for w in data["window"].to_list()], dtype=np.float64)
    y = data["raw_target_rv"].to_numpy()
    old_scores = {}
    for scheme in ("universal", "augmented"):
        variance = np.exp(data[f"{scheme}__pred"].to_numpy()) - 1e-16
        if not (np.isfinite(variance).all() and (variance > 0).all()):
            raise ValueError("invalid frozen forecast")
        old_scores[scheme] = y / variance + np.log(variance)
    old_market = old_scores["universal"] - old_scores["augmented"]
    comparisons = {"baseline_market_increment": old_market}
    floor_rows = []
    for ratio in (1.0, .1):
        tag = "q01" if ratio == 1 else "q01_div10"
        new_scores = {}
        for scheme in ("universal", "augmented"):
            unbounded = np.exp(data[f"offset_{scheme}__pred"].to_numpy()) - delta
            if not np.isfinite(unbounded).all():
                raise ValueError("nonfinite shifted forecast")
            variance = np.maximum(unbounded, delta * ratio)
            new_scores[scheme] = y / variance + np.log(variance)
            floor_rows.append({"floor_ratio": ratio, "scheme": scheme,
                               "floored_keys": int((unbounded < delta * ratio).sum()),
                               "max_score": float(new_scores[scheme].max())})
        market = new_scores["universal"] - new_scores["augmented"]
        comparisons[f"{tag}_market_increment"] = market
        comparisons[f"{tag}_market_increment_change"] = market - old_market
        for scheme in ("universal", "augmented"):
            comparisons[f"{tag}_vs_baseline_{scheme}"] = old_scores[scheme] - new_scores[scheme]
    pl.DataFrame(floor_rows).sort("floor_ratio", "scheme").write_csv(output / "floor_diagnostics.csv")
    scored = data.select(KEYS + ["window", "in_old", "raw_target_rv"])
    for name, value in comparisons.items():
        if not np.isfinite(value).all():
            raise ValueError(f"nonfinite {name}")
        scored = scored.with_columns(pl.Series(name + "__improvement", value))
    scored.write_parquet(output / "scored_comparisons.parquet", compression="zstd")
    daily = scored.group_by("trade_date", "ts_code").agg(
        pl.len().alias("n"), *[pl.col(name + "__improvement").sum()
                               .alias(name + "__qlike__sum") for name in comparisons])
    profile = pl.read_csv(root / "reports_current/sample_heterogeneity_30m/stock_profile.csv")
    ci = pl.concat([bootstrap_group_summary(daily, profile, name, 5, 5000)
                    for name in comparisons])
    ci.sort("comparison", "dimension", "group").write_csv(output / "group_ci.csv")
    overall = ci.filter(pl.col("dimension") == "all").sort("comparison").to_dicts()
    subset_rows = []
    for label, part in (("old_common", scored.filter(pl.col("in_old"))),
                        ("new_zero_targets", scored.filter(~pl.col("in_old")))):
        for name in ("baseline_market_increment", "q01_market_increment", "q01_div10_market_increment"):
            stock = part.group_by("ts_code").agg(pl.col(name + "__improvement").mean())
            subset_rows.append({"subset": label, "comparison": name, "keys": part.height,
                                "stocks_with_keys": stock.height,
                                "stock_equal_improvement": float(stock[name + "__improvement"].mean())})
    pl.DataFrame(subset_rows).sort("comparison", "subset").write_csv(output / "eligibility_split.csv")
    window_rows = []
    for window, part in scored.partition_by("window", as_dict=True).items():
        for name in ("baseline_market_increment", "q01_market_increment", "q01_div10_market_increment"):
            stock = part.group_by("ts_code").agg(pl.col(name + "__improvement").mean())
            window_rows.append({"window": int(window[0]), "comparison": name,
                                "raw_observed_keys": part.height,
                                "new_zero_targets": int((~part["in_old"]).sum()),
                                "stock_equal_improvement": float(stock[name + "__improvement"].mean())})
    pl.DataFrame(window_rows).sort("window", "comparison").write_csv(output / "window_score.csv")
    report = ["# 固定81股五窗口：训练期偏移与未来零目标补评", "",
              "两套LSTM各自在旧原点与目标非零资格上完成训练；冻结权重后，均对未来零目标补做推断。",
              f"共同原始可观测目标 {data.height:,} 键，含新增零目标 {int((~data['in_old']).sum()):,}。",
              "偏移方案每窗δ仅由该窗训练期正RV的1%分位确定；两套方案使用相同股票、窗口、架构和原始RV评分。", "",
              "| 比较 | 股票等权分数改善或差 | 5日块95%区间 |", "|---|---:|---:|"]
    for row in overall:
        report.append(f"| {row['comparison']} | {row['point_qlike_improvement']:+.6f} | [{row['ci_low']:+.6f}, {row['ci_high']:+.6f}] |")
    report += ["", "`market_increment` 为 Universal 减 Augmented；`market_increment_change` 为偏移方案市场增量减旧方案市场增量。",
               "`q01` 方差下界为δ，`q01_div10` 为δ/10；触及次数见 `floor_diagnostics.csv`。",
               "两套训练均沿用旧目标零值排除；本补评只修正冻结模型的评价资格。",
               "偏移规则在看过旧测试结果后设计，属于探索性敏感性分析，不作为新未接触样本验证。"]
    (output / "REPORT.md").write_text("\n".join(report) + "\n")
    (output / "score_manifest.json").write_text(json.dumps({
        "script_sha256": sha256(Path(__file__)),
        "inputs_sha256": {**paths, str(baseline_path): sha256(baseline_path)},
        "offsets_rv_by_window": offsets, "raw_observed_keys": data.height,
        "new_zero_targets": int((~data["in_old"]).sum()),
        "floor_ratios": [1.0, .1], "bootstrap": {"block_days": 5, "reps": 5000, "seed": 42},
    }, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"raw_observed_keys": data.height, "overall": overall}, ensure_ascii=False))


if __name__ == "__main__":
    main()
