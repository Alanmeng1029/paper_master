"""Score frozen causal-clip LSTM predictions including future-zero RV targets."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from audit_fixed81_30m_raw_targets import load_raw_intervals
from report_fixed81_sample_heterogeneity import KEYS, bootstrap_group_summary


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    root = Path("artifacts/research_v3_author")
    output = root / "causal_clip_origin_only_inference_30m"
    paths = {scheme: output / f"scheme={scheme}/predictions.parquet"
             for scheme in ("universal", "augmented")}
    frame = {scheme: pl.read_parquet(path).sort(KEYS) for scheme, path in paths.items()}
    base = frame["universal"].select(KEYS + ["target_trade_date", "window"])
    if base.height != 697_197 or not frame["augmented"].select(
            KEYS + ["target_trade_date", "window"]).equals(base):
        raise ValueError("extended LSTM prediction keys differ")
    if any(d.unique(KEYS).height != d.height for d in frame.values()):
        raise ValueError("duplicate extended keys")
    old_paths = {}
    old = {}
    for scheme in frame:
        old_paths[scheme] = [root / ("causal_clip_pilot_30m" if w == 0 else f"causal_clip_window_{w}") /
                             "lstm_matched" / f"scheme={scheme}" / "predictions.parquet" for w in range(5)]
        old[scheme] = pl.concat([pl.read_parquet(path) for path in old_paths[scheme]]).sort(KEYS)
        matched = frame[scheme].join(old[scheme].select(KEYS), on=KEYS, how="semi")
        if not matched.equals(old[scheme]):
            raise ValueError(f"old {scheme} predictions changed during extension")
    old_keys = old["universal"].select(KEYS)
    if old_keys.height != 696_314 or old_keys.join(base.select(KEYS), on=KEYS, how="anti").height:
        raise ValueError("old-key subset changed")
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
    scored = grid.filter(pl.col("target_is_observed")).join(
        target, on=["target_trade_date", "ts_code", "target_session", "target_time_block"],
        how="left", validate="m:1")
    if scored["raw_target_rv"].null_count() or not scored["structural_complete"].all():
        raise ValueError("raw target missing")
    y = scored["raw_target_rv"].to_numpy()
    for scheme, predictions in frame.items():
        scored = scored.join(predictions.select(KEYS + ["prediction_log_rv"])
                             .rename({"prediction_log_rv": scheme + "__pred"}),
                             on=KEYS, how="inner", validate="1:1")
        variance = np.exp(scored[scheme + "__pred"].to_numpy()) - 1e-16
        if scored.height != len(y) or not (np.isfinite(variance).all() and (variance > 0).all()):
            raise ValueError(f"invalid {scheme} forecast")
        scored = scored.with_columns(pl.Series(scheme + "__score", y / variance + np.log(variance)))
    scored = scored.with_columns((pl.col("universal__score") - pl.col("augmented__score"))
                                 .alias("market_increment__improvement"))
    scored.select(KEYS + ["window", "in_old", "raw_target_rv", "target_zero_flag",
                          "universal__pred", "augmented__pred", "market_increment__improvement"]) \
        .write_parquet(output / "scored_keys.parquet", compression="zstd")
    profile = pl.read_csv(root / "reports_current/sample_heterogeneity_30m/stock_profile.csv")
    daily = scored.group_by("trade_date", "ts_code").agg(
        pl.len().alias("n"), pl.col("market_increment__improvement").sum()
        .alias("market_increment__qlike__sum"))
    ci = bootstrap_group_summary(daily, profile, "market_increment", 5, 5000)
    ci.sort("dimension", "group").write_csv(output / "group_ci.csv")
    overall = ci.filter(pl.col("dimension") == "all").row(0, named=True)
    old_scored = scored.filter(pl.col("in_old"))
    new_scored = scored.filter(~pl.col("in_old"))
    if (new_scored.height != 883 or not (new_scored["raw_target_rv"] == 0).all() or
            new_scored["rv_zero_before_clip"].any() or old_scored.height != 695_978):
        raise ValueError("new eligibility keys differ from audit")
    subsets = []
    for name, part in (("old_common", old_scored), ("new_zero_targets", new_scored)):
        stock = part.group_by("ts_code").agg(pl.col("market_increment__improvement").mean())
        subsets.append({"subset": name, "keys": part.height, "stocks_with_keys": stock.height,
                        "stock_equal_improvement": float(stock["market_increment__improvement"].mean()),
                        "mean_per_key": float(part["market_increment__improvement"].mean()),
                        "median_per_key": float(part["market_increment__improvement"].median())})
    pl.DataFrame(subsets).write_csv(output / "eligibility_split.csv")
    window_rows = []
    for window, part in scored.partition_by("window", as_dict=True).items():
        stock = part.group_by("ts_code").agg(pl.col("market_increment__improvement").mean())
        window_rows.append({"window": window[0], "keys": part.height,
                            "new_zero_targets": int((~part["in_old"]).sum()),
                            "stock_equal_improvement": float(stock["market_increment__improvement"].mean())})
    windows = pl.DataFrame(window_rows).sort("window")
    windows.write_csv(output / "window_score.csv")
    old_windows = pl.read_csv(root / "causal_clip_all_windows_30m/pilot_window_raw_score_lstm.csv") \
        .filter(pl.col("comparison") == "causal_market_increment").sort("window")
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(old_windows["window"].to_list(), old_windows["stock_equal_improvement"].to_list(),
            marker="o", color="#607895", label="Old target eligibility")
    ax.plot(windows["window"].to_list(), windows["stock_equal_improvement"].to_list(),
            marker="o", color="#0b806d", label="Include future-zero targets")
    ax.axhline(0, color="#333333", linewidth=.8)
    ax.set(xticks=list(range(5)), xlabel="Frozen test window",
           ylabel="Stock-equal raw-target score improvement",
           title="Frozen LSTM weights: evaluation eligibility")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "figure_eligibility_by_window.png", dpi=180)
    fig.savefig(output / "figure_eligibility_by_window.svg")
    plt.close(fig)
    report = ["# 固定81股五窗口 LSTM：补评未来零目标", "",
              "原训练权重、训练期归一化及已有预测保持不变；仅对旧规则漏掉的零目标键补做推断。",
              f"完整预测键 {base.height:,}，其中原始目标可评分 {scored.height:,}；新增 {new_scored.height:,} 个可评分键，全部为真实零 RV 目标。",
              f"完整集合股票等权市场信息增量 {overall['point_qlike_improvement']:+.6f}，5日日期块95%区间 [{overall['ci_low']:+.6f}, {overall['ci_high']:+.6f}]。",
              f"旧共同键改善 {subsets[0]['stock_equal_improvement']:+.6f}；新增零目标键在有键的 {subsets[1]['stocks_with_keys']} 股上改善 {subsets[1]['stock_equal_improvement']:+.6f}。",
              "新增键稀疏，子集点估计仅描述这些记录，不作为全股票池推断。",
              "每窗口见 `window_score.csv`，逐股/分组见 `group_ci.csv`，逐键审计见 `scored_keys.parquet`。",
              "这个扩展修正了评估资格使用未来零目标的问题，但沿用旧训练零目标排除、原始缺失标签前值填充和全期固定选股。"]
    (output / "REPORT.md").write_text("\n".join(report) + "\n")
    (output / "score_manifest.json").write_text(json.dumps({
        "script_sha256": sha256(Path(__file__)),
        "extension_manifest_sha256": sha256(output / "manifest.json"),
        "predictions_sha256": {scheme: sha256(path) for scheme, path in paths.items()},
        "old_predictions_sha256": {scheme: [sha256(path) for path in old_paths[scheme]] for scheme in paths},
        "raw_interval_files": raw_files, "eligible_keys": base.height,
        "raw_observed_keys": scored.height, "new_zero_targets": new_scored.height,
        "bootstrap": {"block_days": 5, "reps": 5000, "seed": 42},
    }, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"full_keys": base.height, "raw_observed": scored.height,
                      "new_zero_targets": new_scored.height, "overall": overall}, ensure_ascii=False))


if __name__ == "__main__":
    main()
