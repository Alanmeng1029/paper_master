"""Strict common-sample report for market and industry augmented LSTM/OLS."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import polars as pl

from intraday_volatility.evaluation import (
    add_losses, align_predictions, daily_losses, dm_test, model_confidence_set,
    stock_equal_summary,
)
from intraday_volatility.io import atomic_json, atomic_parquet


ROOT = Path("artifacts/research_v3_author")
OUTPUT = ROOT / "reports_current/industry_lstm_30m"
KEYS = ["trade_date", "ts_code", "session", "time_block"]
RUNS = {
    "market_lstm_augmented": ROOT / "experiments_fixed81/model=lstm/scheme=augmented/horizon=30/layout=day",
    "industry_lstm_augmented": ROOT / "experiments_fixed81_industry_lstm/horizon=30/model=lstm/scheme=industry-augmented",
    "market_ols_augmented": ROOT / "experiments_fixed81_zero_filtered/horizon=30/model=ols/scheme=augmented",
    "industry_ols_augmented": ROOT / "experiments_fixed81_industry/horizon=30/model=ols/scheme=industry-augmented",
}

codes = pl.read_parquet(ROOT / "industry_inputs/horizon=30/members.parquet")["ts_code"].to_list()
frames, hashes, summary = {}, {}, []
for name, run in RUNS.items():
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest.get("bounded") or manifest.get("zero_rv_policy") != "origin-and-target":
        raise ValueError(f"non-comparable run: {run}")
    frame = add_losses(pl.read_parquet(run / "predictions.parquet").filter(pl.col("ts_code").is_in(codes)))
    if frame["ts_code"].n_unique() != 69:
        raise ValueError("comparison is not the frozen 69-stock universe")
    frames[name] = frame
    row = stock_equal_summary(frame, groups=[]).row(0, named=True)
    summary.append({"candidate": name, "rows": frame.height, "stocks": row["symbols"],
                    "stock_equal_qlike": row["qlike"], "stock_equal_log_mse": row["log_mse"]})
    for path in (run / "manifest.json", run / "predictions.parquet"):
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()

aligned, alignment = align_predictions(frames, keys=KEYS)
names = list(RUNS)
daily = daily_losses(aligned, names)
intraday = aligned.group_by(["trade_date", "session", "time_block"]).agg(
    *[pl.col(f"{name}__qlike").mean() for name in names]
).sort(["trade_date", "session", "time_block"])
left, right = "industry_lstm_augmented", "market_lstm_augmented"
dm = dm_test(intraday[f"{left}__qlike"].to_numpy() - intraday[f"{right}__qlike"].to_numpy(), bandwidth=40)
mcs = model_confidence_set(daily.select([f"{name}__qlike" for name in names]).to_numpy(), names,
                           size=.05, reps=5000, block_size=5, seed=42)

OUTPUT.mkdir(parents=True, exist_ok=False)
ranking = sorted(summary, key=lambda row: row["stock_equal_qlike"])
atomic_json(ranking, OUTPUT / "summary.json")
atomic_json({"left": left, "right": right, "negative_favors": left, **dm}, OUTPUT / "dm.json")
atomic_json(mcs, OUTPUT / "mcs.json")
atomic_parquet(daily, OUTPUT / "common_daily_losses.parquet")
atomic_json({"asset": "fixed81_industry_lstm_30m_report_v1", "common_sample": alignment,
             "stocks": 69, "industries": 15,
             "dm": "30-minute cross-sectional mean QLIKE; Bartlett HAC bandwidth 40 bins",
             "mcs": "daily equal-stock QLIKE; circular 5-day blocks; 5000 draws; seed42; size5%",
             "input_hashes": hashes}, OUTPUT / "manifest.json")

lines = ["# 行业增强 LSTM：30分钟正式五窗口比较", "",
         "比较限定在15个非单例行业的69只股票，并在完全相同的预测键和标签上评分。", "",
         "|方案|股票等权 QLIKE|股票等权 log-MSE|", "|---|---:|---:|"]
for row in ranking:
    lines.append(f"|{row['candidate']}|{row['stock_equal_qlike']:.6f}|{row['stock_equal_log_mse']:.6f}|")
lines += ["", "## 推断", "",
          f"行业增强 LSTM 减市场增强 LSTM 的 QLIKE 差值为 {dm['mean_difference']:.6f}，DM p={dm['pvalue']:.4f}。",
          "5% MCS保留：" + ", ".join(mcs["included"]) + "。", "",
          "## 结论边界", "",
          "行业增强 LSTM 使用静态行业标签和目标股票之外的同行业平均 log-RV。结果不代表动态行业分类、图网络或行业与市场变量同时输入的模型。"]
(OUTPUT / "REPORT.md").write_text("\n".join(lines) + "\n")
print(json.dumps({"output": str(OUTPUT), "ranking": [r["candidate"] for r in ranking],
                  "dm_pvalue": dm["pvalue"], "mcs": mcs["included"]}, ensure_ascii=False))
