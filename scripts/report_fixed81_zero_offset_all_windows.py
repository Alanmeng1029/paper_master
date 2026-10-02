"""Five-window raw-RV comparison of training-only offset and frozen clipping."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    output = root / "causal_clip_offset_all_windows_30m"
    output.mkdir(parents=True, exist_ok=True)
    source = root / "causal_clip_origin_only_inference_30m/scored_keys.parquet"
    base = pl.read_parquet(source).filter(pl.col("in_old")).sort(KEYS)
    if base.height != 695_978 or base["window"].n_unique() != 5:
        raise ValueError("old common raw-observed key set changed")
    offsets = {}
    paths = {}
    for window in range(5):
        family = "causal_clip_offset_pilot_30m" if window == 0 else f"causal_clip_offset_window_{window}"
        root_window = root / family
        offset_manifest = root_window / "offset_manifest.json"
        offset_data = json.loads(offset_manifest.read_text())
        if int(offset_data.get("window_index", 0)) != window:
            raise ValueError("offset window manifest mismatch")
        offsets[window] = offset_data["offset_rv"]
        paths[str(offset_manifest)] = sha256(offset_manifest)
    delta = np.array([offsets[w] for w in base["window"].to_list()], dtype=np.float64)
    data = base.select(KEYS + ["window", "raw_target_rv", "universal__pred", "augmented__pred"])
    for scheme in ("universal", "augmented"):
        files = [root / ("causal_clip_offset_pilot_30m" if w == 0 else f"causal_clip_offset_window_{w}") /
                 "lstm_origin_and_target" / f"scheme={scheme}" / "predictions.parquet" for w in range(5)]
        predictions = pl.concat([pl.read_parquet(file) for file in files]).sort(KEYS)
        if predictions.height != 696_314 or predictions.unique(KEYS).height != predictions.height:
            raise ValueError(f"offset {scheme} prediction inventory changed")
        data = data.join(predictions.select(KEYS + ["prediction_log_rv"])
                         .rename({"prediction_log_rv": f"offset_{scheme}__pred"}),
                         on=KEYS, how="inner", validate="1:1")
        if data.height != base.height:
            raise ValueError(f"offset {scheme} missing raw-observed common keys")
        for file in files:
            paths[str(file)] = sha256(file)
    y = data["raw_target_rv"].to_numpy()
    baseline_scores = {}
    for scheme in ("universal", "augmented"):
        variance = np.exp(data[f"{scheme}__pred"].to_numpy()) - 1e-16
        if not (np.isfinite(variance).all() and (variance > 0).all()):
            raise ValueError("invalid old frozen variance")
        baseline_scores[scheme] = y / variance + np.log(variance)
    baseline_market = baseline_scores["universal"] - baseline_scores["augmented"]
    comparisons = {"baseline_market_increment": baseline_market}
    floor_rows = []
    for ratio in (1.0, .1):
        tag = "q01" if ratio == 1.0 else "q01_div10"
        candidate_scores = {}
        for scheme in ("universal", "augmented"):
            unbounded = np.exp(data[f"offset_{scheme}__pred"].to_numpy()) - delta
            if not np.isfinite(unbounded).all():
                raise ValueError("nonfinite offset forecast")
            variance = np.maximum(unbounded, delta * ratio)
            candidate_scores[scheme] = y / variance + np.log(variance)
            floor_rows.append({"floor_ratio": ratio, "scheme": scheme,
                               "floored_keys": int((unbounded < delta * ratio).sum()),
                               "max_score": float(candidate_scores[scheme].max()),
                               "median_score": float(np.median(candidate_scores[scheme]))})
        candidate_market = candidate_scores["universal"] - candidate_scores["augmented"]
        comparisons[f"{tag}_market_increment"] = candidate_market
        comparisons[f"{tag}_market_increment_change"] = candidate_market - baseline_market
        for scheme in ("universal", "augmented"):
            comparisons[f"{tag}_vs_baseline_{scheme}"] = baseline_scores[scheme] - candidate_scores[scheme]
    pl.DataFrame(floor_rows).sort("floor_ratio", "scheme") \
        .write_csv(output / "floor_diagnostics.csv")
    scored = data.select(KEYS + ["window"])
    for name, value in comparisons.items():
        if not np.isfinite(value).all():
            raise ValueError(f"nonfinite {name}")
        scored = scored.with_columns(pl.Series(name + "__improvement", value))
    scored.write_parquet(output / "scored_keys.parquet", compression="zstd")
    daily = scored.group_by("trade_date", "ts_code").agg(
        pl.len().alias("n"), *[pl.col(name + "__improvement").sum()
                               .alias(name + "__qlike__sum") for name in comparisons])
    profile = pl.read_csv(root / "reports_current/sample_heterogeneity_30m/stock_profile.csv")
    ci = pl.concat([bootstrap_group_summary(daily, profile, name, 5, 5000)
                    for name in comparisons])
    ci.sort("comparison", "dimension", "group").write_csv(output / "group_ci.csv")
    overall = ci.filter(pl.col("dimension") == "all").sort("comparison").to_dicts()
    window_rows = []
    for window, part in scored.partition_by("window", as_dict=True).items():
        for name in ("baseline_market_increment", "q01_market_increment", "q01_div10_market_increment"):
            stock = part.group_by("ts_code").agg(pl.col(name + "__improvement").mean())
            window_rows.append({"window": int(window[0]), "comparison": name,
                                "raw_observed_keys": part.height, "n_stocks": stock.height,
                                "stock_equal_improvement": float(stock[name + "__improvement"].mean()),
                                "positive_stocks": int((stock[name + "__improvement"] > 0).sum())})
    windows = pl.DataFrame(window_rows).sort("window", "comparison")
    windows.write_csv(output / "window_score.csv")
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for name, label, color in [
        ("baseline_market_increment", "Training-only clipping", "#607895"),
        ("q01_market_increment", "Clipping + training q01 offset", "#0b806d"),
    ]:
        points = windows.filter(pl.col("comparison") == name).sort("window")
        ax.plot(points["window"].to_list(), points["stock_equal_improvement"].to_list(),
                marker="o", color=color, linewidth=1.8, label=label)
    ax.axhline(0, color="#333333", linewidth=.8)
    ax.set(xticks=list(range(5)), xlabel="Frozen test window",
           ylabel="Stock-equal raw-target score improvement",
           title="LSTM market-history increment: training-derived RV offset")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "figure_market_increment_by_window.png", dpi=180)
    fig.savefig(output / "figure_market_increment_by_window.svg")
    plt.close(fig)
    report = ["# 固定81股五窗口：训练期正RV分位偏移对照", "",
              "每个窗口仅用该窗口训练期、81股原始可观测正RV的1%分位确定δ；保留原点与目标非零训练资格。",
              f"共同原始可观测目标 {data.height:,} 键；同一模型架构、窗口、成员、种子与训练预算。",
              "候选预测方差取 max(exp(预测log值)−δ, δ)；δ/10 为固定的下界敏感性。", "",
              "| 比较 | 股票等权分数改善或差 | 5日块95%区间 |", "|---|---:|---:|"]
    for row in overall:
        report.append(f"| {row['comparison']} | {row['point_qlike_improvement']:+.6f} | [{row['ci_low']:+.6f}, {row['ci_high']:+.6f}] |")
    report += ["", "`market_increment` 为 Universal 减 Augmented；`market_increment_change` 为偏移方案市场增量减原方案市场增量。",
               "`vs_baseline_*` 为相同架构原方案分数减偏移方案分数。",
               "本对照只替换训练期确定的log偏移及其影响的自身/市场序列与标签，不改变训练资格；仍沿用固定全期选股和旧目标零值筛选。",
               "该偏移方案是在查看原结果后设计，属于敏感性分析，五个窗口不是新的未接触测试集。",
               "逐窗口、分组、下界触发和逐键审计分别见 `window_score.csv`、`group_ci.csv`、`floor_diagnostics.csv`、`scored_keys.parquet`。"]
    (output / "REPORT.md").write_text("\n".join(report) + "\n")
    (output / "manifest.json").write_text(json.dumps({
        "script_sha256": sha256(Path(__file__)), "inputs_sha256": {**paths, str(source): sha256(source)},
        "offsets_rv_by_window": offsets, "raw_observed_keys": data.height,
        "floor_ratios": [1.0, .1], "bootstrap": {"block_days": 5, "reps": 5000, "seed": 42},
    }, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"raw_observed_keys": data.height, "overall": overall}, ensure_ascii=False))


if __name__ == "__main__":
    main()
