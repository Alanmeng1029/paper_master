"""Audit existing seed-42 forecasts and report robustness without fitting models.

The primary statistic averages losses within each stock, then across stocks.
All comparisons require identical complete keys; failures never drop records.
"""
from __future__ import annotations

import argparse
from datetime import date
import json
import math
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from intraday_volatility.industry_core import VERSION, digest
from report_fixed81_sample_heterogeneity import build_bootstrap_weights

KEYS = ["ts_code", "trade_date", "target_trade_date", "window"]
METRICS = ["qlike", "log_mse"]


def checked_predictions(frame: pl.DataFrame, reference: pl.DataFrame | None = None) -> pl.DataFrame:
    keys = KEYS + (["session", "time_block"] if "session" in frame.columns else [])
    required = keys + ["target_log_rv", "prediction_log_rv"]
    if not frame.height or any(c not in frame.columns for c in required):
        raise ValueError("empty or missing required prediction columns")
    if frame.select(required).null_count().sum_horizontal().item():
        raise ValueError("null prediction key, label or prediction")
    if frame.unique(keys).height != frame.height:
        raise ValueError("duplicate prediction keys")
    result = frame.select(required).sort(keys)
    values = result.select("target_log_rv", "prediction_log_rv").to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("nonfinite prediction or label")
    if reference is not None:
        other_keys = KEYS + (["session", "time_block"] if "session" in reference.columns else [])
        if keys != other_keys or not result.select(keys + ["target_log_rv"]).equals(
                reference.sort(keys).select(keys + ["target_log_rv"])):
            raise ValueError("prediction keys or labels differ; intersection is forbidden")
    # Independent implementation: exp(d)-1-d, rather than importing add_losses.
    error = values[:, 0] - values[:, 1]
    with np.errstate(over="raise", invalid="raise"):
        qlike = np.exp(error) - 1.0 - error
        mse = np.square(error)
    if not np.isfinite(qlike).all() or not np.isfinite(mse).all():
        raise ValueError("nonfinite recomputed loss")
    return result.with_columns(pl.Series("qlike", qlike), pl.Series("log_mse", mse))


def loss_matrices(frame: pl.DataFrame, columns: list[str]):
    daily = frame.group_by("trade_date", "ts_code").agg(
        pl.col(columns).sum(), pl.len().alias("n"))
    dates = sorted(daily["trade_date"].unique().to_list())
    stocks = sorted(daily["ts_code"].unique().to_list())
    di = {v: i for i, v in enumerate(dates)}
    si = {v: i for i, v in enumerate(stocks)}
    count = np.zeros((len(dates), len(stocks)), dtype=float)
    values = {c: np.zeros_like(count) for c in columns}
    for row in daily.iter_rows(named=True):
        d, s = di[row["trade_date"]], si[row["ts_code"]]
        count[d, s] = row["n"]
        for c in columns:
            values[c][d, s] = row[c]
    if not (count.sum(axis=0) > 0).all():
        raise ValueError("stock has no records")
    return dates, stocks, count, values


def bootstrap_statistics(values: np.ndarray, counts: np.ndarray, weights: np.ndarray):
    denominator = weights @ counts
    if not np.isfinite(values).all() or not np.isfinite(counts).all() or (denominator <= 0).any():
        raise ValueError("invalid bootstrap cells or stock with no resampled records")
    by_stock = values.sum(axis=0) / counts.sum(axis=0)
    draws_by_stock = (weights @ values) / denominator
    return by_stock, draws_by_stock


def inference(point: float, draws: np.ndarray) -> dict:
    lower, upper = np.quantile(draws, [.025, .975])
    p = (1 + np.count_nonzero(np.abs(draws - point) >= abs(point))) / (len(draws) + 1)
    return {"improvement": float(point), "ci_low": float(lower), "ci_high": float(upper),
            "p_raw": float(p)}


def holm_adjust(rows: list[dict]) -> None:
    previous = 0.0
    for rank, row in enumerate(sorted(rows, key=lambda r: r["p_raw"])):
        previous = max(previous, min(1.0, (len(rows) - rank) * row["p_raw"]))
        row["p_holm"] = previous


def comparison_specs(task="30m", include_nextday=True):
    result = []
    for model in ["ols", "lstm"]:
        for b, d in [("B", "D"), ("A", "B"), ("A", "C"), ("A", "D")] + (
                [("B", "E"), ("E", "D")] if model == "lstm" else []):
            result.append((f"{task}_{model}_{b}_{d}_s42", (task, model, b),
                           (task, model, d), f"{task}_primary" if (b, d) == ("B", "D") else "exploratory"))
    if not include_nextday:
        return result
    for task in ["daily2daily", "intraday60m2daily"]:
        for b, d in [("B", "D"), ("B", "E"), ("E", "D")]:
            result.append((f"{task}_{b}_{d}", (task, "lstm", b), (task, "lstm", d),
                           "nextday_primary" if (b, d) == ("B", "D") else "exploratory"))
    for scheme in ["B", "D"]:
        result.append((f"resolution_{scheme}", ("daily2daily", "lstm", scheme),
                       ("intraday60m2daily", "lstm", scheme), "nextday_primary"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--task", choices=["30m", "60m"], default="30m")
    args = parser.parse_args()
    project = Path(__file__).resolve().parent.parent
    new60 = args.task == "60m"
    root = project / "artifacts/research_v3_author" / ("industry_core_60m_frozen_v1" if new60 else VERSION)
    original = project / "output/行业核心实验/全量结果"
    out = args.output_root or project / ("output/60分钟行业扩展/全量结果" if new60 else "output/行业核心实验/现有预测稳健性复核")
    out.mkdir(parents=True, exist_ok=True)
    freeze = json.loads((root / "freeze.json").read_text())
    old_validation = {} if new60 else json.loads((original / "validation.json").read_text())
    hashes = {}
    verified = set()
    hash_rows = []

    def check(path, expected=None, kind="input"):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        if str(path) not in hashes:
            hashes[str(path)] = digest(path)
        actual = hashes[str(path)]
        if expected is not None and actual != expected:
            raise ValueError(f"changed frozen {kind}: {path}")
        if (str(path), kind) not in verified:
            hash_rows.append({"path": str(path), "sha256": actual, "kind": kind,
                              "matches_recorded_hash": expected is not None})
            verified.add((str(path), kind))
        return actual

    check(root / "freeze.json", kind="freeze")
    if not new60:
        check(original / "validation.json", kind="previous_validation")
    else:
        for path, value in freeze["hashes"].items():
            check(path, value, "frozen_source")
    classification_path = root / "classification.csv"
    check(classification_path, freeze["output_hashes"][str(classification_path)], "classification")
    profile = pl.read_csv(classification_path).filter("industry_core_member").sort("ts_code")
    members = profile["ts_code"].to_list()
    if members != sorted(freeze["training_members"]) or len(members) != 69:
        raise ValueError("training membership mismatch")
    calendar_path = project / "artifacts/research_v3_author/reference/trading_calendar.parquet"
    check(calendar_path, freeze["hashes"][str(calendar_path)], "calendar")
    calendar = pl.read_parquet(calendar_path).filter("is_observed_market_day")["trade_date"].to_list()
    expected_by_task, coverage_rows, source_rows = {}, [], []
    frames, model_rows, window_audits = {}, [], []
    specs = comparison_specs(args.task, not new60)
    for task, model, scheme in sorted({r for spec in specs for r in spec[1:3]}):
        job = root / f"runs/task={task}/model={model}/scheme={scheme}/seed=42"
        run_path, pred_path = job / "run.json", job / "predictions.parquet"
        check(run_path, kind="run")
        run = json.loads(run_path.read_text())
        identity = run["identity"]
        if run["status"] != "complete" or run["completed_windows"] != list(range(5)):
            raise ValueError(f"incomplete five-window run {job}")
        if identity["seed"] != 42 or sorted(identity["training_members"]) != members:
            raise ValueError("seed or training members changed")
        check(pred_path, None if new60 else old_validation["input_hashes"][str(pred_path)], "aggregate_prediction")
        for path, previous_hash in identity["hashes"].items():
            is_source = Path(path).suffix in [".py", ".yaml", ".rs"]
            actual = check(path, None if is_source and not new60 else previous_hash, "training_identity")
            source_rows.append({"task": task, "model": model, "scheme": scheme, "path": path,
                                "recorded_sha256": previous_hash, "current_sha256": actual,
                                "source_changed_since_training": actual != previous_hash})
        frame = checked_predictions(pl.read_parquet(pred_path))
        if sorted(frame["ts_code"].unique().to_list()) != members:
            raise ValueError("prediction membership changed")
        if task not in expected_by_task:
            expected, covered = [], []
            reference_scheme = "A" if task in ["30m", "60m"] else "B"
            keys = KEYS + (["session", "time_block"] if task in ["30m", "60m"] else [])
            cols = [c for c in keys if c != "window"] + ["target_log_rv", "sample_eligible"]
            for code in members:
                feature_path = root / f"features/task={task}/scheme={reference_scheme}/stock={code}/rows.parquet"
                check(feature_path, freeze["output_hashes"][str(feature_path)], "frozen_expected_keys")
                source = pl.read_parquet(feature_path, columns=cols)
                for wi, window in enumerate(identity["windows"]):
                    left, right = (window[1], window[2]) if task in ["30m", "60m"] else (window["test_start"], window["test_end"])
                    grid = source.filter(pl.col("trade_date") >= calendar[left])
                    if right < len(calendar):
                        grid = grid.filter(pl.col("trade_date") < calendar[right])
                    usable = grid.filter("sample_eligible")
                    covered.append({"task": task, "ts_code": code, "window": wi,
                                    "potential_rows": grid.height, "eligible_rows": usable.height,
                                    "excluded_by_frozen_eligibility": grid.height - usable.height})
                    expected.append(usable.drop("sample_eligible").with_columns(
                        pl.lit(wi).alias("window"), pl.lit(0.).alias("prediction_log_rv")))
            expected_by_task[task] = pl.concat(expected)
            coverage_rows.extend(covered)
        frame = checked_predictions(frame, expected_by_task[task])
        pieces = []
        for wi in range(5):
            wd = job / f"window={wi}"
            complete_path = wd / "complete.json"
            check(complete_path, None if new60 else old_validation["input_hashes"][str(complete_path)], "window_completion")
            complete = json.loads(complete_path.read_text())
            if not complete["checkpoint_reload_passed"]:
                raise ValueError("historical checkpoint reload failed")
            for filename, expected_hash in complete["output_hashes"].items():
                check(wd / filename, expected_hash, "window_output_or_checkpoint")
            part = checked_predictions(pl.read_parquet(wd / "predictions.parquet"))
            checked_predictions(part, frame.filter(pl.col("window") == wi))
            if not np.array_equal(part["prediction_log_rv"], frame.filter(pl.col("window") == wi)["prediction_log_rv"]):
                raise ValueError("window and aggregate predictions differ")
            if part.height != complete["rows"]:
                raise ValueError("window row count differs")
            pieces.append(part)
            models = json.loads((wd / "models.json").read_text())
            window_audits.append({"task": task, "model": model, "scheme": scheme,
                                 "window": wi, "rows": part.height,
                                 "recorded_reload_max_error": models["reload_max_abs_error"],
                                 "checkpoint_hashes_verified": True})
        checked_predictions(pl.concat(pieces), frame)
        frames[(task, model, scheme)] = frame
        stat = frame.group_by("ts_code").agg(pl.col(METRICS).mean())
        model_rows.append({"experiment": f"{task}_{model}_{scheme}_s42", "task": task,
                           "model": model, "scheme": scheme, "seed": 42, "rows": frame.height,
                           "stocks": 69, "windows": 5, "eligible_prediction_coverage": 1.,
                           **{m: stat[m].mean() for m in METRICS}})
        print(f"audited {task}/{model}/{scheme}: {frame.height:,} rows", flush=True)

    comparison_rows, stock_rows, group_rows, contrast_rows = [], [], [], []
    window_rows, leave_rows, tail_rows, stress_rows, leave_window_rows = [], [], [], [], []
    weights_cache = {}
    for name, base_id, expanded_id, family in specs:
        base, expanded = frames[base_id], frames[expanded_id]
        checked_predictions(base, expanded)
        paired = base.select(KEYS + (["session", "time_block"] if "session" in base.columns else []))
        paired = paired.with_columns(*[pl.Series(m, base[m] - expanded[m]) for m in METRICS],
                                     pl.Series("symmetric_loss", (base["qlike"] + expanded["qlike"]) / 2))
        dates, stocks, counts, values = loss_matrices(paired, METRICS)
        if stocks != members:
            raise ValueError("stock order mismatch")
        stock = paired.group_by("ts_code").agg(pl.col(METRICS).mean(), pl.len().alias("rows")).sort("ts_code")
        stock = stock.join(profile.select("ts_code", "industry", "market", "liquidity_group"), on="ts_code", validate="1:1").sort("ts_code")
        for row in stock.iter_rows(named=True):
            stock_rows.append({"comparison": name, **row})
        blocks = [5, 1, 10] if family != "exploratory" else [5]
        for block in blocks:
            cache_key = (tuple(dates), block)
            if cache_key not in weights_cache:
                weights_cache[cache_key] = build_bootstrap_weights(dates, block, 5000, 42)
            weights = weights_cache[cache_key]
            for metric in METRICS:
                by_stock, draws_by_stock = bootstrap_statistics(values[metric], counts, weights)
                point = float(by_stock.mean())
                base_loss = base.group_by("ts_code").agg(pl.col(metric).mean())[metric].mean()
                expanded_loss = expanded.group_by("ts_code").agg(pl.col(metric).mean())[metric].mean()
                result = {"comparison": name, "family": family, "metric": metric,
                          "block_days": block, "replicates": 5000, "rows": paired.height, "stocks": 69,
                          "baseline_loss": base_loss, "expanded_loss": expanded_loss,
                          "relative_improvement": point / base_loss,
                          "stocks_improved": int((by_stock > 0).sum()),
                          "median_stock_improvement": float(np.median(by_stock)),
                          **inference(point, draws_by_stock.mean(axis=1))}
                comparison_rows.append(result)
                if block != 5:
                    continue
                for dimension in ["industry", "market", "liquidity_group"]:
                    for label in sorted(stock[dimension].unique()):
                        indices = np.flatnonzero(stock[dimension].to_numpy() == label)
                        group_rows.append({"comparison": name, "metric": metric, "dimension": dimension,
                                           "group": label, "stocks": len(indices),
                                           "stocks_improved": int((by_stock[indices] > 0).sum()),
                                           **inference(float(by_stock[indices].mean()), draws_by_stock[:, indices].mean(axis=1))})
                for dimension, high, low in [("market", "创业板", "主板"),
                                               ("liquidity_group", "高组（池内）", "低组（池内）")]:
                    hi = np.flatnonzero(stock[dimension].to_numpy() == high)
                    lo = np.flatnonzero(stock[dimension].to_numpy() == low)
                    if not len(hi) or not len(lo):
                        raise ValueError("missing planned contrast group")
                    contrast_rows.append({"comparison": name, "metric": metric, "dimension": dimension,
                                          "contrast": f"{high}−{low}", "family": "exploratory",
                                          **inference(float(by_stock[hi].mean() - by_stock[lo].mean()),
                                                      draws_by_stock[:, hi].mean(axis=1) - draws_by_stock[:, lo].mean(axis=1))})
                for dimension in ["ts_code", "industry"]:
                    for label in sorted(stock[dimension].unique()):
                        remain = stock.filter(pl.col(dimension) != label)[metric].to_numpy()
                        leave_rows.append({"comparison": name, "metric": metric, "dimension": dimension,
                                           "left_out": label, "stocks": len(remain), "improvement": float(remain.mean())})
        for wi in range(5):
            split = paired.filter(pl.col("window") == wi)
            stat = split.group_by("ts_code").agg(pl.col(METRICS).mean())
            for metric in METRICS:
                window_rows.append({"comparison": name, "metric": metric, "window": wi,
                                    "rows": split.height, "stocks": stat.height,
                                    "improvement": stat[metric].mean(),
                                    "stocks_improved": int((stat[metric] > 0).sum())})
                remainder = paired.filter(pl.col("window") != wi).group_by("ts_code").agg(pl.col(metric).mean())
                if remainder.height != 69:
                    raise ValueError("leave-one-window diagnostic lost a stock")
                leave_window_rows.append({"comparison": name, "metric": metric,
                                          "left_out_window": wi, "stocks": remainder.height,
                                          "improvement": remainder[metric].mean()})
        q = stock["qlike"].to_numpy()
        positives = np.sort(q[q > 0])[::-1]
        for k in [1, 5, 10]:
            tail_rows.append({"comparison": name, "kind": "top_positive_stock_contribution",
                              "k": k, "positive_contribution_share": float(positives[:k].sum() / positives.sum()) if len(positives) else 0.,
                              "absolute_contribution_share": float(np.sort(np.abs(q))[::-1][:k].sum() / np.abs(q).sum()) if np.abs(q).sum() else 0.})
        # Fixed 1% symmetric-date diagnostic, exploratory and never replacing the full sample.
        daily_score = paired.group_by("trade_date", "ts_code").agg(pl.col("symmetric_loss").mean()).group_by("trade_date").agg(pl.col("symmetric_loss").mean()).sort(["symmetric_loss", "trade_date"], descending=[True, False])
        n_tail = max(1, math.ceil(daily_score.height * .01))
        excluded = daily_score.head(n_tail)["trade_date"].to_list()
        retained = paired.filter(~pl.col("trade_date").is_in(excluded))
        retained_stock = retained.group_by("ts_code").agg(pl.col(METRICS).mean())
        if retained_stock.height != 69:
            raise ValueError("tail diagnostic lost an entire stock")
        for metric in METRICS:
            stress_rows.append({"comparison": name, "metric": metric, "family": "exploratory",
                                "rule": "exclude top ceil(1% dates) by paired symmetric mean QLIKE",
                                "dates_removed": n_tail, "rows_retained": retained.height,
                                "full_improvement": stock[metric].mean(),
                                "retained_improvement": retained_stock[metric].mean(),
                                "excluded_dates": ";".join(str(d) for d in excluded)})
        print(f"recomputed {name}", flush=True)
    # QLIKE is the registered primary metric; log-MSE inference is exploratory.
    for family in ["30m_primary", "60m_primary", "nextday_primary"]:
        holm_adjust([r for r in comparison_rows if r["family"] == family and r["metric"] == "qlike" and r["block_days"] == 5])

    model_table = pl.DataFrame(model_rows)
    comparisons = pl.DataFrame(comparison_rows, infer_schema_length=None)
    checks = []
    if not new60:
        old_model_path = original / "model_summary.csv"
        old_comparison_path = original / "paired_comparisons.csv"
        for p in [old_model_path, old_comparison_path]:
            check(p, old_validation["output_hashes"][str(p)], "previous_report")
        old_models = pl.read_csv(old_model_path)
        for row in old_models.iter_rows(named=True):
            new = model_table.filter(pl.col("experiment") == row["experiment"]).row(0, named=True)
            for metric in METRICS:
                error = abs(new[metric] - row[metric])
                if error > 1e-12:
                    raise ValueError("independent model loss differs from frozen report")
                checks.append({"kind": "model", "name": row["experiment"], "field": metric, "abs_error": error})
        for row in pl.read_csv(old_comparison_path).iter_rows(named=True):
            new = comparisons.filter((pl.col("comparison") == row["comparison"]) & (pl.col("block_days") == row["block_days"]) & (pl.col("metric") == "qlike")).row(0, named=True)
            for field in ["improvement", "ci_low", "ci_high", "p_raw"] + (["p_holm"] if row["p_holm"] is not None else []):
                error = abs(new[field] - row[field])
                if error > 1e-12:
                    raise ValueError(f"independent paired result differs: {row['comparison']} {field}: {error}")
                checks.append({"kind": "comparison", "name": row["comparison"], "field": field, "abs_error": error})
    tables = {"model_summary": model_rows, "paired_comparisons": comparison_rows,
              "stock_improvements": stock_rows, "group_effects": group_rows,
              "group_contrasts": contrast_rows, "window_consistency": window_rows,
              "leave_one_sensitivity": leave_rows, "tail_concentration": tail_rows,
              "leave_one_window": leave_window_rows,
              "tail_date_stress": stress_rows, "sample_coverage": coverage_rows,
              "window_artifact_audit": window_audits, "source_identity_audit": source_rows,
              "independent_replication_checks": checks, "input_hashes": hash_rows}
    for name, rows in tables.items():
        if rows:
            pl.DataFrame(rows, infer_schema_length=None).write_csv(out / f"{name}.csv")
    summary = []
    for result in comparison_rows:
        if result["metric"] != "qlike" or result["block_days"] != 5:
            continue
        name = result["comparison"]
        wins = [r for r in window_rows if r["comparison"] == name and r["metric"] == "qlike"]
        industries = [r for r in group_rows if r["comparison"] == name and r["metric"] == "qlike" and r["dimension"] == "industry"]
        row = dict(result)
        row["positive_windows"] = sum(r["improvement"] > 0 for r in wins)
        row["positive_industries"] = sum(r["improvement"] > 0 for r in industries)
        row["industry_count"] = len(industries)
        window_values = [r["improvement"] for r in leave_window_rows if r["comparison"] == name and r["metric"] == "qlike"]
        row["leave_window_min"] = min(window_values)
        row["leave_window_max"] = max(window_values)
        for dimension in ["ts_code", "industry"]:
            vals = [r["improvement"] for r in leave_rows if r["comparison"] == name and r["metric"] == "qlike" and r["dimension"] == dimension]
            row[f"leave_{dimension}_min"] = min(vals)
            row[f"leave_{dimension}_max"] = max(vals)
        stress = next(r for r in stress_rows if r["comparison"] == name and r["metric"] == "qlike")
        row["without_tail_dates_improvement"] = stress["retained_improvement"]
        row["tail_dates_removed"] = stress["dates_removed"]
        summary.append(row)
    (out / "thesis_evidence.json").write_text(json.dumps({"status": "passed", "seed": 42,
        "retrained_models": 0, "models": len(frames), "window_fits": len(window_audits),
        "protocol": "unchanged frozen preprocessing; previously observed exploratory test sets",
        "inference": "stock equal, 5000 synchronized circular date blocks; 60m Holm family of 2" if new60 else "stock equal, 5000 synchronized circular date blocks; separate Holm families 2 and 4",
        "comparisons": summary}, ensure_ascii=False, indent=2))
    pl.DataFrame(summary, infer_schema_length=None).write_csv(out / "thesis_evidence.csv")
    if new60:
        write_60m_report(out, summary, comparison_rows, model_rows)
    else:
        write_report(out, summary, comparison_rows, model_rows, checks, coverage_rows, source_rows)
        make_figure(out, summary, comparison_rows)
    check(Path(__file__).resolve(), kind="report_code")
    helper = project / "scripts/report_fixed81_sample_heterogeneity.py"
    check(helper, kind="bootstrap_helper")
    validation = {"status": "passed", "date": "2026-10-05" if new60 else "2026-10-04", "retrained_models": 0,
                  "prediction_schemes": len(frames), "completed_window_artifacts": len(window_audits),
                  "comparisons": len(specs), "independent_numeric_checks": len(checks),
                  "max_replication_abs_error": max((r["abs_error"] for r in checks), default=0.),
                  "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=project, text=True).strip(),
                  "input_hashes": hashes, "output_hashes": {str(p): digest(p) for p in out.iterdir() if p.is_file() and p.name != "validation.json"},
                  "limitations": ["Existing forecasts only; no fresh checkpoint inference was performed.",
                                  "Checkpoint files match original reload-verified manifests.",
                                  "Seed 42 only; no seed variation.",
                                  "Static classifications and original frozen full-sample preprocessing remain.",
                                  "Tail-date stress is post-hoc exploratory and never replaces primary full-sample inference."]}
    (out / "validation.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2))
    print(json.dumps({"status": "passed", "root": str(out), "numeric_checks": len(checks),
                      "max_error": validation["max_replication_abs_error"]}, ensure_ascii=False), flush=True)


def write_60m_report(out, summary, comparisons, models):
    lines=["# 下一60分钟行业实验：全量结果", "", "固定69股、15个静态行业；市场仍固定81股。OLS A/B/C/D及LSTM A/B/C/D/E共45项五窗口拟合，种子42。20日历史，LSTM沿用原60分钟80步block布局。统计表保留所有合格预测；历史测试仍为探索性。", "", "## 模型三线表数据", "", "|模型|输入|QLIKE|log-MSE|共同键|", "|---|---|---:|---:|---:|"]
    for r in models:
        lines.append(f"|{r['model']}|{r['scheme']}|{r['qlike']:.9f}|{r['log_mse']:.9f}|{r['rows']}|")
    lines += ["", "## 信息改善与覆盖", "", "|比较|QLIKE改善|95%区间|Holm p（仅主族）|股票|行业|窗口|", "|---|---:|---|---:|---:|---:|---:|"]
    for r in summary:
        p=f"{r['p_holm']:.4f}" if r.get('p_holm') is not None else "探索性"
        lines.append(f"|{r['comparison']}|{r['improvement']:.9f}|[{r['ci_low']:.9f}, {r['ci_high']:.9f}]|{p}|{r['stocks_improved']}/69|{r['positive_industries']}/15|{r['positive_windows']}/5|")
    lines += ["", "## 模型和指标边界", "", "OLS/LSTM B→D为预定两项QLIKE比较族，主5日块5000次并作Holm；1/10日块、log-MSE、分组、容量与尾部见CSV。收益为基准减扩展，正值更好。股票先各自按合格记录平均，再跨股票等权。区间不要求显著改善。保留静态标签、原冻结选池/截尾和原点/目标零资格。80步60分钟与20步30分钟行业LSTM的布局不同，跨期限差异不解释为纯期限因果。", "", "## 每项实验卡片", ""]
    for r in models:
        channels={'A':'自身','B':'自身+81股市场','C':'自身+LOO行业','D':'自身+81股市场+LOO行业','E':'自身+市场+重复市场'}[r['scheme']]
        lines += [f"### 60m / {r['model']} / {r['scheme']}", "", f"- 问题：{channels}用于下一60分钟预测的损失与覆盖；B/D识别市场以外的行业增量。", f"- 输入：同69股冻结60分钟观测、{channels}；处理为20日/80位置历史，沿用原截尾、对数目标和资格。", "- 训练：五扩展窗口；OLS带截距使用全拟合段；LSTM训练归一化、250日验证选最佳log-MSE轮次，seed42、batch1024、lr0.001、100轮上限、patience10。", f"- 输出：检查点、归一化（LSTM）、逐键预测、样本审计与资源记录；QLIKE={r['qlike']:.9f}，log-MSE={r['log_mse']:.9f}。", "- 来源：A/B沿用原共享/市场框架；C/D行业通道、E容量对照与分类一致性为本文增加。结论须结合配对区间，模型平均损失不单独证明新增信息有效。", "- 限制：静态行业、回顾性选池/截尾/零资格、单种子、已查看历史测试。", ""]
    (out/'REPORT.md').write_text("\n".join(lines)+"\n")
    primary=[r for r in summary if r['family']=='60m_primary']
    fig,ax=plt.subplots(figsize=(7,3))
    for i,r in enumerate(primary):
        ax.plot([r['ci_low'],r['ci_high']],[i,i],color='#174d70')
        ax.plot(r['improvement'],i,'o',color='#174d70')
    ax.axvline(0,color='gray',linewidth=.8)
    ax.set_yticks(range(len(primary)),[r['comparison'] for r in primary])
    ax.set_xlabel('Stock-equal QLIKE improvement (95% interval)')
    fig.tight_layout();fig.savefig(out/'industry60_summary.png',dpi=180);fig.savefig(out/'industry60_summary.pdf');plt.close(fig)


def write_report(out, summary, comparisons, models, checks, coverage, sources):
    rows = ["# 现有预测稳健性复核：冻结口径、种子42、无重新训练", "",
        "复核日期：2026-10-04。范围为69股、15个非单例静态行业，15个模型/输入方案和75项窗口拟合。保持原论文参照的数据处理与原评价资格，不修改截尾、填充或共同信息序列。复用已查看的历史预测，因此仍属于探索性评价。", "",
        "## 1. 完整性与独立复算", "",
        f"共完成{len(checks)}项旧报告数值对照，最大绝对差{max(r['abs_error'] for r in checks):.3g}。所有正式预测逐键重新计算QLIKE和log-MSE；重复键、空键、缺失键、标签不一致及非有限预测均直接失败，不允许以取交集或删除记录通过。", "",
        "汇总预测和75个逐窗口预测一致；每个窗口的模型文件、归一化参数与预测文件均核验原完成记录的SHA-256。原记录中的检查点重载验收均通过。本次只核验该历史重载证据及文件完整性，没有重新推断或训练。冻结特征资格生成预期键，69股预测对预期合格键覆盖率均为100%。这个比例不代表覆盖全部原始时点，原资格筛选排除的行数见sample_coverage.csv。", "",
        "## 2. 损失、权重与推断", "",
        "令d=目标log-RV−预测log-RV，QLIKE=exp(d)−1−d，log-MSE=d²。这里严格复核原冻结标签上的损失，不切换为原始未截尾RV。先在每只股票内对全部合格预测行取均值，再对69只股票等权；改善为基准损失−扩展损失，正值更好。每次日期块重采样同步作用于所有股票，在抽样后重新计算每股损失和样本数，随后股票等权。", "",
        "主报告使用5日循环日期块、5000次重复、bootstrap随机数种子42；1日和10日块检验依赖结构敏感性。该随机数种子不代表增加训练种子。双侧p值以重采样差值减去点估计构造零假设中心化分布，并使用加一修正。30分钟OLS/LSTM B→D属于2项比较族；次日两项B→D和两项日频→日内属于独立4项比较族；仅主QLIKE的5日块p值作Holm校正，区间为逐项95%区间。log-MSE、分组、容量和尾部结果均作探索性诊断。", "",
        "## 3. 核心结果与覆盖", "",
        "|比较|QLIKE改善|相对改善|5日块95%区间|Holm p|改善股票|正向行业|正向窗口|",
        "|---|---:|---:|---|---:|---:|---:|---:|"]
    for r in summary:
        if r["family"] == "exploratory":
            continue
        rows.append(f"|{r['comparison']}|{r['improvement']:.9f}|{r['relative_improvement']:.2%}|[{r['ci_low']:.9f}, {r['ci_high']:.9f}]|{r['p_holm']:.4f}|{r['stocks_improved']}/69|{r['positive_industries']}/15|{r['positive_windows']}/5|")
    rows += ["", "## 4. 日期块、留一与指标一致性", "",
        "|比较|1日块区间|10日块区间|留一股票范围|留一行业范围|留一窗口范围|log-MSE改善与5日块区间|",
        "|---|---|---|---|---|---|---|"]
    for r in summary:
        if r["family"] == "exploratory":
            continue
        relevant = [x for x in comparisons if x["comparison"] == r["comparison"]]
        one = next(x for x in relevant if x["metric"] == "qlike" and x["block_days"] == 1)
        ten = next(x for x in relevant if x["metric"] == "qlike" and x["block_days"] == 10)
        mse = next(x for x in relevant if x["metric"] == "log_mse" and x["block_days"] == 5)
        rows.append(f"|{r['comparison']}|[{one['ci_low']:.6f}, {one['ci_high']:.6f}]|[{ten['ci_low']:.6f}, {ten['ci_high']:.6f}]|[{r['leave_ts_code_min']:.6f}, {r['leave_ts_code_max']:.6f}]|[{r['leave_industry_min']:.6f}, {r['leave_industry_max']:.6f}]|[{r['leave_window_min']:.6f}, {r['leave_window_max']:.6f}]|{mse['improvement']:.6f} [{mse['ci_low']:.6f}, {mse['ci_high']:.6f}]|")
    rows += ["", "## 5. 等宽容量对照", "",
        "E输入为自身＋市场＋重复市场，D输入为自身＋市场＋LOO行业，D/E具有相同输入宽度、网络结构、batch1024及训练预算。重复市场不会增加新的信息，但会改变参数化和优化轨迹；因此E是容量/参数化诊断，不能单凭E→D把差异解释为行业信息的因果效应。", "",
        "|比较|QLIKE改善|95%区间|改善股票|正向窗口|", "|---|---:|---|---:|---:|"]
    for r in summary:
        if "_B_E" in r["comparison"] or "_E_D" in r["comparison"]:
            rows.append(f"|{r['comparison']}|{r['improvement']:.9f}|[{r['ci_low']:.9f}, {r['ci_high']:.9f}]|{r['stocks_improved']}/69|{r['positive_windows']}/5|")
    rows += ["", "30分钟LSTM中，D相对B没有主QLIKE优势，D相对等宽E更差；行业通道的额外价值缺乏稳健支持。次日D可优于等宽E，但E本身往往劣于较窄的B，且D对B仍没有清楚改善，因此不能据D优于E宣称行业信息已经有效。", "",
        "## 6. 尾部与分组诊断", "",
        "逐股表和分组表同时报告行业、板块、首次测试前流动性分组。创业板−主板、高流动性−低流动性的改善差直接使用同一套同步重采样计算区间；不以一组显著而另一组不显著来推断组间差异。细行业为探索性展示。", "",
        "尾部集中度在tail_concentration.csv中报告：按每股改善计算前1/5/10股占全部正贡献的比例，以及前1/5/10股占全部绝对贡献的比例。该分解用于判断收益集中程度，不作为显著性检验。", "",
        "附加压力测试按每项比较的基准与扩展QLIKE均值对日期评分，删除最高ceil(1%×日期数)个日期时同步删除两模型和全部股票当日记录。该规则对两模型对称，只作事后探索性诊断；完整样本仍是主结论。", "",
        "|比较|完整样本改善|剔除尾部日期后改善|剔除日期数|", "|---|---:|---:|---:|"]
    for r in summary:
        if r["family"] != "exploratory":
            rows.append(f"|{r['comparison']}|{r['improvement']:.9f}|{r['without_tail_dates_improvement']:.9f}|{r['tail_dates_removed']}|")
    rows += ["", "## 7. 结论的适用范围", "",
        "本次检验支持把行业信息收益表述为模型与预测期限条件下的结果：30分钟OLS的增量证据较强；30分钟和次日LSTM未形成控制市场后的稳定行业QLIKE优势；日内信息到次日预测的收益具有更一致的总体证据，但窗口差异和尾部敏感性必须同时展示。精确留一范围、窗口方向与尾部剔除结果以上表为准，不能概括成所有时期、行业和模型都有效。", "",
        "全样本选池/截尾、原点和目标零值资格、静态行业分类历史有效性未知等原协议边界保留披露。本次没有新独立测试集、没有预处理重设计、没有额外训练种子。新69股和旧81股LSTM还存在batch1024与2048/4096的差异，旧81股只作背景参照，不能用于单独识别训练成员变化。", "",
        "## 8. 可复现产物", "",
        "运行：`PYTHONPATH=src .venv-research/bin/python scripts/report_industry_existing_robustness.py`。详细来源与哈希见validation.json和input_hashes.csv；论文可直接引用thesis_evidence.csv/json、paired_comparisons.csv、window_consistency.csv和robustness_summary.pdf。训练代码历史身份变化单列source_identity_audit.csv；预测和权重的原始产物哈希不允许变化。"]
    (out / "REPORT.md").write_text("\n".join(rows) + "\n")


def make_figure(out, summary, comparisons):
    plt.rcParams["font.family"] = "PingFang SC"
    plt.rcParams["axes.unicode_minus"] = False
    primary = [r for r in summary if r["family"] != "exploratory"]
    labels = ["30分钟 OLS：行业增量", "30分钟 LSTM：行业增量", "日频→次日：行业增量",
              "60分钟→次日：行业增量", "次日B：日内输入增量", "次日D：日内输入增量"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.45, 1]})
    for i, r in enumerate(primary):
        for block, offset, color in [(1, -.18, "#91a9bd"), (5, 0, "#174d70"), (10, .18, "#bd793d")]:
            x = next(x for x in comparisons if x["comparison"] == r["comparison"] and x["metric"] == "qlike" and x["block_days"] == block)
            axes[0].plot([x["ci_low"], x["ci_high"]], [i + offset] * 2, color=color, linewidth=1.7)
            axes[0].plot(x["improvement"], i + offset, "o", color=color, markersize=4, label=f"{block}日日期块" if i == 0 else None)
    axes[0].axvline(0, color="#777777", linewidth=.8)
    axes[0].set_yticks(range(len(primary)), labels)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("股票等权 QLIKE 改善及95%区间")
    axes[0].legend(frameon=False, fontsize=9)
    x = np.arange(len(primary))
    axes[1].bar(x - .18, [r["improvement"] for r in primary], .36, color="#174d70", label="完整样本")
    axes[1].bar(x + .18, [r["without_tail_dates_improvement"] for r in primary], .36, color="#bd793d", label="剔除1%尾部日期（探索性）")
    axes[1].axhline(0, color="#777777", linewidth=.8)
    axes[1].set_xticks(x, ["OLS\n行业", "LSTM\n行业", "日频\n行业", "日内\n行业", "B\n分辨率", "D\n分辨率"])
    axes[1].set_ylabel("QLIKE 改善")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "robustness_summary.pdf")
    fig.savefig(out / "robustness_summary.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
