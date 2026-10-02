"""Score first-window causal clipping OLS pilot on one raw observable target."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from audit_fixed81_30m_raw_targets import load_raw_intervals
from report_fixed81_sample_heterogeneity import KEYS, bootstrap_group_summary, manifest_prediction_paths


RUNS = {
    "formal_universal": ("formal", "universal"),
    "formal_augmented": ("formal", "augmented"),
    "causal_universal": ("causal", "universal"),
    "causal_augmented": ("causal", "augmented"),
}
PAIRS = {
    "formal_market_increment": ("formal_universal", "formal_augmented"),
    "causal_market_increment": ("causal_universal", "causal_augmented"),
    "causal_vs_formal_universal": ("formal_universal", "causal_universal"),
    "causal_vs_formal_augmented": ("formal_augmented", "causal_augmented"),
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("artifacts/research_v3_author"))
    p.add_argument("--bootstrap-reps", type=int, default=5000)
    p.add_argument("--model", choices=["ols", "lstm"], default="ols")
    p.add_argument("--all-windows", action="store_true",
                   help="Compare five matched LSTM windows after all runs finish")
    args = p.parse_args()
    if args.all_windows and args.model != "lstm":
        raise ValueError("all-windows validation is currently implemented for LSTM only")
    root = args.root
    output = root / ("causal_clip_all_windows_30m" if args.all_windows else "causal_clip_pilot_30m")
    output.mkdir(parents=True, exist_ok=True)
    formal_paths = manifest_prediction_paths(root)
    suffix = "" if args.model == "ols" else "_lstm"
    frames = {}
    inputs = {}
    for name, (version, scheme) in RUNS.items():
        if version == "formal":
            path = formal_paths[f"{args.model}_{scheme}"]
            d = pl.read_parquet(path)
        elif args.all_windows:
            paths = [root / ("causal_clip_pilot_30m" if window == 0 else f"causal_clip_window_{window}") /
                     "lstm_matched" / f"scheme={scheme}" / "predictions.parquet" for window in range(5)]
            d = pl.concat([pl.read_parquet(pth) for pth in paths])
            for pth in paths:
                inputs[str(pth)] = hashlib.sha256(pth.read_bytes()).hexdigest()
            path = None
        else:
            path = output / ("experiments/horizon=30/model=ols" if args.model == "ols" else "lstm_matched") / f"scheme={scheme}" / "predictions.parquet"
            d = pl.read_parquet(path)
        if not args.all_windows:
            d = d.filter(pl.col("window") == 0)
        d = d.sort(KEYS)
        if d.unique(KEYS).height != d.height:
            raise ValueError(f"duplicate keys in {name}")
        frames[name] = d
        if path is not None:
            inputs[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    required = KEYS + ["target_trade_date", "window"]
    baseline = frames["formal_universal"].select(required)
    expected_rows = 696_314 if args.all_windows else 161_338
    if baseline.height != expected_rows:
        raise ValueError(f"expected {expected_rows} common rows, found {baseline.height}")
    if any(not f.select(required).equals(baseline) for f in frames.values()):
        raise ValueError("pilot and formal test keys/target dates/windows differ")
    labels_differ = {}
    for name, d in frames.items():
        if name.startswith("causal"):
            old = frames[name.replace("causal", "formal")]["target_log_rv"].to_numpy()
            new = d["target_log_rv"].to_numpy()
            labels_differ[name] = {"rows": int(np.count_nonzero(old != new)),
                                   "max_abs_log_difference": float(np.max(np.abs(old - new)))}
    raw, raw_files = load_raw_intervals(root, baseline["trade_date"].min(),
                                        baseline["target_trade_date"].max(), baseline["ts_code"].unique().to_list())
    target = raw.select("trade_date", "ts_code", "session", "time_block", "rv_1m", "structural_complete") \
        .rename({"trade_date": "target_trade_date", "session": "target_session",
                 "time_block": "target_time_block", "rv_1m": "raw_target_rv"})
    obs_files = sorted((root / "observations_fixed81_zero_flags/horizon=30").glob("stock=*/observations.parquet"))
    obs = pl.read_parquet(obs_files).sort("ts_code", "trade_date", "slot")
    obs = obs.with_columns(
        pl.col("session").shift(-1).over("ts_code").alias("target_session"),
        pl.col("time_block").shift(-1).over("ts_code").alias("target_time_block"),
        pl.col("is_observed").shift(-1).over("ts_code").alias("target_is_observed"))
    grid = baseline.join(obs.select(KEYS + ["target_session", "target_time_block", "target_is_observed"]),
                         on=KEYS, how="left", validate="1:1")
    grid = grid.filter(pl.col("target_is_observed")).join(
        target, on=["target_trade_date", "ts_code", "target_session", "target_time_block"],
        how="left", validate="m:1")
    if grid["raw_target_rv"].null_count() or not grid["structural_complete"].all():
        raise ValueError("pilot raw target is not structurally observed")
    y = grid["raw_target_rv"].to_numpy()
    if not (np.isfinite(y).all() and (y >= 0).all()):
        raise ValueError("invalid raw RV")
    for name, d in frames.items():
        grid = grid.join(d.select(KEYS + ["prediction_log_rv"]).rename({"prediction_log_rv": name + "__pred"}),
                         on=KEYS, how="inner", validate="1:1")
        if grid.height != len(y):
            raise ValueError(f"missing prediction for {name}")
        v = np.exp(grid[name + "__pred"].to_numpy()) - 1e-16
        if not (np.isfinite(v).all() and (v > 0).all()):
            raise ValueError(f"invalid implied variance from {name}")
        score = y / v + np.log(v)
        if not np.isfinite(score).all():
            raise ValueError(f"nonfinite raw Gaussian score from {name}")
        grid = grid.with_columns(pl.Series(name + "__score", score))
    for label, (old, new) in PAIRS.items():
        grid = grid.with_columns((pl.col(old + "__score") - pl.col(new + "__score"))
                                 .alias(label + "__improvement"))
    cols = [label + "__improvement" for label in PAIRS]
    profile = pl.read_csv(root / "reports_current/sample_heterogeneity_30m/stock_profile.csv")
    stock = (grid.group_by("ts_code").agg(pl.len().alias("n"), pl.col(cols).mean())
             .join(profile.select("ts_code", "industry", "market", "liquidity_group"),
                   on="ts_code", validate="1:1"))
    stock.sort("ts_code").write_csv(output / f"pilot_stock_raw_score{suffix}.csv")
    window_rows = []
    for window, subset in grid.partition_by("window", as_dict=True).items():
        per_stock = subset.group_by("ts_code").agg(pl.col(cols).mean())
        for label in PAIRS:
            improvement = per_stock[label + "__improvement"]
            window_rows.append({"window": int(window[0]), "comparison": label,
                                "n_keys": subset.height, "n_stocks": per_stock.height,
                                "stock_equal_improvement": float(improvement.mean()),
                                "positive_stocks": int((improvement > 0).sum())})
    window_frame = pl.DataFrame(window_rows).sort("window", "comparison")
    window_frame.write_csv(output / f"pilot_window_raw_score{suffix}.csv")
    if args.all_windows:
        fig, ax = plt.subplots(figsize=(8, 4.4))
        for comparison, label, color in [
            ("formal_market_increment", "Full-sample clipping", "#607895"),
            ("causal_market_increment", "Training-only clipping", "#0b806d"),
        ]:
            points = window_frame.filter(pl.col("comparison") == comparison).sort("window")
            ax.plot(points["window"].to_list(), points["stock_equal_improvement"].to_list(),
                    marker="o", linewidth=1.8, color=color, label=label)
        ax.axhline(0, color="#333333", linewidth=.8)
        ax.set(xticks=list(range(5)), xlabel="Frozen test window",
               ylabel="Stock-equal raw-target score improvement",
               title="LSTM market-history increment by window")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(output / "figure_market_increment_by_window.png", dpi=180)
        fig.savefig(output / "figure_market_increment_by_window.svg")
        plt.close(fig)
    daily = grid.group_by("trade_date", "ts_code").agg(
        pl.len().alias("n"), *[pl.col(label + "__improvement").sum().alias(label + "__qlike__sum") for label in PAIRS])
    daily.sort("trade_date", "ts_code").write_parquet(output / f"pilot_stock_day_scores{suffix}.parquet")
    ci = pl.concat([bootstrap_group_summary(daily, profile, label, 5, args.bootstrap_reps) for label in PAIRS])
    ci = ci.rename({"point_qlike_improvement": "point_raw_score_improvement"})
    ci.sort("comparison", "dimension", "group").write_csv(output / f"pilot_group_ci{suffix}.csv")
    all_rows = ci.filter(pl.col("dimension") == "all").sort("comparison").to_dicts()
    period = "五个窗口" if args.all_windows else "首个测试窗口"
    report = [f"# 固定81股{period}{args.model.upper()}训练期截尾敏感性", "",
              f"原有{args.model.upper()}训练脚本与Rust特征程序在同一固定81股上运行。每个窗口分别由该窗口训练期估计RV截尾界限，并据此重算市场平均log-RV。",
              f"{period}共同预测键 {baseline.height:,}；原始可观测目标 {grid.height:,}；读取原始区间文件 {raw_files} 个。",
              "所有方案在同一未截尾原始RV上评分；改善=左侧基准分数−右侧方案分数。",
              "`*_market_increment` 比较同一预处理下的 Universal 与 Augmented；`causal_vs_formal_*` 比较正式全样本截尾与训练期截尾。", "",
              "| 比较 | 股票等权Gaussian分数改善 | 5日块95%区间 |", "|---|---:|---:|"]
    for row in all_rows:
        report.append(f"| {row['comparison']} | {row['point_raw_score_improvement']:+.6f} | [{row['ci_low']:+.6f}, {row['ci_high']:+.6f}] |")
    report += ["", "逐窗口结果见 `pilot_window_raw_score" + suffix + ".csv`。"]
    limitation = ("这是五窗口预处理敏感性实验；它仍沿用未来目标零值筛选和全期固定池。" if args.all_windows else
                  f"这是一个窗口、{args.model.upper()}两方案的预处理敏感性试产；它沿用未来目标零值筛选和全期固定池。其他窗口需要按各窗口训练期分别估计截尾界限。")
    report += ["", f"{args.model.upper()} Universal 与 Augmented 的旧/新标签差异计数见 `pilot_manifest{suffix}.json`。",
               limitation,
               "", f"逐股和分组结果：`pilot_stock_raw_score{suffix}.csv`、`pilot_group_ci{suffix}.csv`；复算材料：`pilot_stock_day_scores{suffix}.parquet`。"]
    (output / f"PILOT_REPORT{suffix}.md").write_text("\n".join(report) + "\n")
    manifest = {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "inputs_sha256": inputs, "pairs": PAIRS, "labels_differ": labels_differ,
                "raw_interval_files": raw_files, "common_keys": baseline.height,
                "raw_observed_keys": grid.height, "bootstrap": {"block_days": 5, "reps": args.bootstrap_reps, "seed": 42}}
    (output / f"pilot_manifest{suffix}.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"common_keys": baseline.height, "raw_observed_keys": grid.height,
                      "all": all_rows}, ensure_ascii=False))


if __name__ == "__main__":
    main()
