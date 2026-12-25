"""Independent losses, synchronized date-block inference and explicit coverage."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import numpy as np
import polars as pl

from .postdefense import PROJECT, KEYS, matrix, job_name, digest, verify_hashes, read_freeze
from .postdefense_train import checked_predictions
from .io import atomic_json


def comparison_specs():
    comparisons = []
    def add(family, name, terms):
        comparisons.append(dict(family=family, comparison=name, terms=terms))
    for h in (30, 60):
        for model in ("har", "xgboost", "mlp"):
            add("P1", f"{h}_{model}_industry", [(69, h, model, "B", 1), (69, h, model, "I", -1)])
        for model in ("ols", "xgboost", "mlp", "lstm"):
            add("P2", f"{h}_{model}_cluster", [(81, h, model, "B", 1), (81, h, model, "K", -1)])
        for model in ("ols", "lstm", "xgboost"):
            add("P4", f"{h}_{model}_beyond_industry", [(69, h, model, "I", 1), (69, h, model, "IK", -1)])
        for model in ("attention", "grn", "attention_grn"):
            add("P5", f"{h}_{model}_architecture_B", [(81, h, "lstm", "B", 1), (81, h, model, "B", -1)])
            add("P5", f"{h}_{model}_cluster", [(81, h, model, "B", 1), (81, h, model, "K", -1)])
            add("P5", f"{h}_{model}_interaction", [(81, h, model, "B", 1), (81, h, model, "K", -1), (81, h, "lstm", "B", -1), (81, h, "lstm", "K", 1)])
        for model, scheme in (("lstm", "E"), ("lstm", "R"), ("ols", "R")):
            add("diagnostic", f"{h}_{model}_{scheme}_vs_K", [(81, h, model, scheme, 1), (81, h, model, "K", -1)])
    return comparisons


def holm_with_missing(rows, total):
    # Unobserved predeclared hypotheses retain p=1; pilot does not shrink family.
    previous = 0.
    for rank, row in enumerate(sorted(rows, key=lambda r: r["p_raw"])):
        previous = max(previous, min(1., (total - rank) * row["p_raw"]))
        row["p_holm"] = previous
        row["planned_family_size"] = total


def report(root, pilot=False):
    sys.path.insert(0, str(PROJECT / "scripts"))
    from report_fixed81_sample_heterogeneity import build_bootstrap_weights
    from report_industry_existing_robustness import loss_matrices, bootstrap_statistics, inference
    frozen = read_freeze(root)
    specs = matrix()
    frames, summaries, resources, stocks, coverage = {}, [], [], [], []
    for job in specs:
        directory = root / "runs" / job_name(job)
        marker = directory / "complete.json"
        row = {**job, "stages": ",".join(job["stages"]), "status": "pending"}
        if not marker.exists():
            coverage.append(row)
            continue
        meta = json.loads(marker.read_text())
        if meta["identity"]["freeze_hash"] != digest(root / "freeze.json"):
            raise ValueError("result belongs to different freeze")
        verify_hashes({str(directory / p): h for p, h in meta["hashes"].items()})
        if meta["peak_rss_bytes"] > 8 * 2**30:
            raise ValueError("resource gate failed")
        frame = checked_predictions(pl.read_parquet(directory / "predictions.parquet"))
        if sorted(frame["ts_code"].unique().to_list()) != frozen["members"][str(job["pool"])]:
            raise ValueError("incomplete prediction membership")
        key = (job["pool"], job["horizon"], job["model"], job["scheme"])
        frames.setdefault(key, []).append(frame)
        resources.append({**row, "status": "reused_verified" if meta["reused"] else "completed", **{k: meta[k] for k in ("seconds", "peak_rss_bytes", "reused", "rows", "checkpoint_reload_max_error")}})
        coverage.append({**row, "status": "reused_verified" if meta["reused"] else "completed"})
    frames = {k: checked_predictions(pl.concat(v)) for k, v in frames.items()}
    # Every implemented arm in a pool/horizon must have identical keys by window.
    for pool in (69, 81):
        for h in (30, 60):
            for window in range(5):
                reference = None
                for key, frame in frames.items():
                    if key[:2] != (pool, h):
                        continue
                    part = frame.filter(pl.col("window") == window)
                    if part.is_empty():
                        continue
                    checked_predictions(part, reference)
                    reference = part
    for key, frame in frames.items():
        stock = frame.group_by("ts_code").agg(pl.col("qlike", "log_mse").mean(), pl.len().alias("rows")).sort("ts_code")
        info = dict(pool=key[0], horizon=key[1], model=key[2], scheme=key[3])
        summaries.append({**info, "qlike": stock["qlike"].mean(), "log_mse": stock["log_mse"].mean(), "rows": frame.height,
                          "stocks": stock.height, "windows": ",".join(str(w) for w in sorted(frame["window"].unique().to_list()))})
        stocks.extend({**info, **r} for r in stock.to_dicts())
    comparisons, weight_cache = [], {}
    for spec in comparison_specs():
        keys = [tuple(t[:4]) for t in spec["terms"]]
        if any(k not in frames for k in keys):
            continue
        selected = [frames[k] for k in keys]
        # Partial stage execution is reported as coverage, never intersected.
        window_sets = [set(f["window"].unique().to_list()) for f in selected]
        if any(s != window_sets[0] for s in window_sets):
            continue
        for f in selected[1:]:
            checked_predictions(f, selected[0])
        contrast = selected[0].select(KEYS).with_columns(*[
            pl.Series(metric, sum(t[4] * f[metric].to_numpy() for t, f in zip(spec["terms"], selected, strict=True)))
            for metric in ("qlike", "log_mse")])
        dates, names, counts, values = loss_matrices(contrast, ["qlike", "log_mse"])
        for block in frozen["config"]["bootstrap_block_days"]:
            cache_key = (tuple(dates), block)
            if cache_key not in weight_cache:
                weight_cache[cache_key] = build_bootstrap_weights(dates, block, frozen["config"]["bootstrap_replicates"], 42)
            for metric in ("qlike", "log_mse"):
                by_stock, draws = bootstrap_statistics(values[metric], counts, weight_cache[cache_key])
                comparisons.append(dict(family=spec["family"], comparison=spec["comparison"], metric=metric, block_days=block,
                    **inference(float(by_stock.mean()), draws.mean(axis=1)), positive_stock_fraction=float((by_stock > 0).mean()),
                    windows=",".join(map(str, sorted(window_sets[0]))), p_holm=None, planned_family_size=None))
    family_sizes = {f: sum(s["family"] == f for s in comparison_specs()) for f in ("P1", "P2", "P4", "P5")}
    for family, size in family_sizes.items():
        holm_with_missing([r for r in comparisons if r["family"] == family and r["metric"] == "qlike" and r["block_days"] == 5], size)
    out = root / "reports"
    out.mkdir(exist_ok=True)
    for filename, data in [("coverage", coverage), ("summary", summaries), ("resources", resources), ("per_stock", stocks), ("comparisons", comparisons)]:
        if data:
            pl.DataFrame(data).write_csv(out / f"{filename}.csv")
    channel_rows, position_rows = [], []
    for row in resources:
        directory = root / "runs" / job_name(row)
        source = directory / "diagnostics.json"
        if not source.exists():
            raise ValueError(f"P7 diagnostic artifact missing: {source}")
        diagnostic = json.loads(source.read_text())["stocks"]
        info = {k: row[k] for k in ("pool", "horizon", "model", "scheme", "window")}
        channel_names = list(diagnostic[0]["perturbation_mean"])
        base = np.mean([s["diagnostic_modes_mean"]["base"] for s in diagnostic], axis=0)
        for channel in channel_names:
            value = np.mean([s["perturbation_mean"][channel] for s in diagnostic], axis=0)
            channel_rows.append({**info, "diagnostic": f"replace_{channel}_with_training_mean", "qlike": float(value[0]),
                                 "log_mse": float(value[1]), "qlike_increase": float(value[0]-base[0])})
        for mode in diagnostic[0]["diagnostic_modes_mean"]:
            if mode == "base": continue
            value = np.mean([s["diagnostic_modes_mean"][mode] for s in diagnostic], axis=0)
            channel_rows.append({**info, "diagnostic": mode, "qlike": float(value[0]), "log_mse": float(value[1]),
                                 "qlike_increase": float(value[0]-base[0])})
        for field in ("gradient_abs_standardized_mean", "gradient_abs_raw", "attention_mean", "gate_mean"):
            if diagnostic[0].get(field) is None: continue
            values = np.mean([s[field] for s in diagnostic], axis=0)
            if values.ndim == 2: values = values.mean(axis=1)
            position_rows.extend({**info, "quantity": field, "position": i, "value": float(v)} for i, v in enumerate(values))
    if channel_rows: pl.DataFrame(channel_rows).write_csv(out / "diagnostic_channels.csv")
    if position_rows: pl.DataFrame(position_rows).write_csv(out / "diagnostic_positions.csv")
    if pilot:
        expected = [j for j in specs if j["horizon"] == 30 and j["window"] == 0]
        if any(not (root / "runs" / job_name(j) / "complete.json").exists() for j in expected):
            raise ValueError("pilot cannot pass with missing matrix cells")
        if os.environ.get("POSTDEFENSE_SKIP_P6", "0") == "1":
            p6_window = None
        else:
            unseen = json.loads((root / "unseen/window=2/complete.json").read_text())
            if unseen["status"] != "passed" or unseen["freeze_hash"] != digest(root / "freeze.json"):
                raise ValueError("P6 first available window failed")
            verify_hashes(unseen["source_hashes"])
            verify_hashes({str(root / "unseen/window=2" / p): h for p, h in unseen["hashes"].items()})
            p6_window = 2
        atomic_json(dict(status="passed", freeze_hash=digest(root / "freeze.json"),
                         first_window_specs=len(expected), newly_fitted=sum(not r["reused"] for r in resources if r["window"] == 0 and r["horizon"] == 30),
                         input_validation_hash=digest(root / "input_validation.json"),
                         p6_window=p6_window, full_started=False,
                         estimates="Scale observed training time by expanding training rows; stopping epochs and 60m cost remain uncertain"), root / "pilot_gate.json")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    primary = [r for r in comparisons if r["metric"] == "qlike" and r["block_days"] == 5 and r["family"] != "diagnostic"]
    if primary:
        fig, ax = plt.subplots(figsize=(11, max(5, len(primary) * .28)))
        for i, row in enumerate(primary):
            ax.plot([row["ci_low"], row["ci_high"]], [i, i], color="#59768b")
            ax.plot(row["improvement"], i, "o", color="#157a6e")
        ax.set_yticks(range(len(primary)), [r["comparison"] for r in primary], fontsize=8)
        ax.axvline(0, color="gray", linewidth=.8)
        ax.set_xlabel("QLIKE improvement / interaction (positive favors extension); 95% date-block CI")
        ax.set_title("Pilot / available windows — exploratory, not full-window evidence")
        fig.tight_layout(); fig.savefig(out / "improvement_intervals.png", dpi=160); plt.close(fig)
    if resources:
        for r in resources:
            r["estimated_remaining_same_horizon_seconds"] = 0. if r["reused"] else r["seconds"] * sum((750 + 250 * w) / 750 for w in range(1, 5))
        pl.DataFrame(resources).write_csv(out / "resource_estimates.csv")
    if position_rows:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for quantity, ax in zip(("attention_mean", "gate_mean"), axes):
            selected = pl.DataFrame(position_rows).filter(pl.col("quantity") == quantity)
            if not selected.is_empty():
                for group in selected.partition_by(["horizon", "model", "scheme", "window"]):
                    label = f"{group['horizon'][0]}m {group['model'][0]} {group['scheme'][0]} w{group['window'][0]}"
                    ax.plot(group["position"], group["value"], label=label)
                ax.legend(fontsize=6)
            ax.set_title(quantity); ax.set_xlabel("Historical position (oldest first)")
        fig.tight_layout(); fig.savefig(out / "attention_and_gates.png", dpi=160); plt.close(fig)
    lines = ["# 答辩后实验：已完成范围与首窗结果", "", "仅按实际存在并验收的产物报告。30分钟首窗不等于五窗口全量完成；60分钟输入检查不等于训练验收。", "",
             "## 股票等权损失", "", "|池|期限|模型|输入|窗口|QLIKE|log-MSE|", "|---|---|---|---|---|---:|---:|"]
    for r in summaries:
        lines.append(f"|{r['pool']}|{r['horizon']}|{r['model']}|{r['scheme']}|{r['windows']}|{r['qlike']:.6f}|{r['log_mse']:.6f}|")
    lines += ["", "## 范围与解释", "", f"已验收窗口规格：{len(resources)}；完整队列：{len(specs)}（含既有69股B/I参照）。完整覆盖见coverage.csv。",
              "QLIKE与log-MSE均先股票内平均、再股票等权；主5日同步循环日期块5000次，1/10日块为敏感性。",
              f"预设Holm族大小：{family_sizes}。首窗缺少的假设按p=1保留，不能将首窗称为完整确认性检验。",
              "交互项为新结构B→K改善减原LSTM的B→K改善，直接复算四格损失。",
              "聚类训练期拟合、验证/测试冻结；保留原选池与截尾回顾性。30m day与60m block布局不同。",
              "全部正负结果保留；Attention/门控和输入扰动只表示预测依赖，不构成因果机制。",
              "资源外推只按首窗耗时与扩展样本比例估计，包含诊断开销；不是完成期限承诺。",
              "P6仅使用固定16股、原81股市场与冻结共享模型；逐股OLS另拟合，窗前自身截尾仍不是全流程PIT。", "",
              "输入扰动见diagnostic_channels.csv；梯度、Attention、GRN门控位置统计见diagnostic_positions.csv。均为股票等权；线性原单位梯度与神经网络标准化梯度不能直接比较量级。",
              "30分钟Attention选择20个历史日位置；不是对160个半小时时段分别分配权重。",
              "![首窗改善区间](improvement_intervals.png)", "", "![Attention与门控](attention_and_gates.png)", ""]
    (out / "REPORT.md").write_text("\n".join(lines))
    atomic_json(dict(status="passed", completed_specs=len(resources), full_specs=len(specs),
                     family_sizes=family_sizes, frozen_hash=digest(root / "freeze.json")), out / "validation.json")
