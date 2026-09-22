"""Common-sample comparison of market-wide and static-industry OLS schemes."""
from __future__ import annotations

import hashlib
from itertools import combinations
import json
from pathlib import Path

import polars as pl

from intraday_volatility.evaluation import (
    add_losses,
    align_predictions,
    daily_losses,
    dm_test,
    model_confidence_set,
    stock_equal_summary,
)
from intraday_volatility.io import atomic_json, atomic_parquet


ROOT = Path("artifacts/research_v3_author")
OUTPUT = ROOT / "reports_current/industry_pooling_30m"
KEYS = ["trade_date", "ts_code", "session", "time_block"]
BASE = ROOT / "experiments_fixed81_zero_filtered/horizon=30/model=ols"
INDUSTRY = ROOT / "experiments_fixed81_industry/horizon=30/model=ols"
RUNS = {
    "single": BASE / "scheme=single",
    "universal": BASE / "scheme=universal",
    "market_augmented": BASE / "scheme=augmented",
    "industry_universal": INDUSTRY / "scheme=industry-universal",
    "industry_augmented": INDUSTRY / "scheme=industry-augmented",
}

mapping = pl.read_parquet(ROOT / "industry_inputs/horizon=30/members.parquet")
codes = mapping["ts_code"].to_list()
frames = {}
hashes = {}
summary = []
for name, run in RUNS.items():
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest.get("bounded") or manifest.get("zero_rv_policy") != "origin-and-target":
        raise ValueError(f"non-comparable run: {run}")
    frame = pl.read_parquet(run / "predictions.parquet").filter(pl.col("ts_code").is_in(codes))
    if frame["ts_code"].n_unique() != 69:
        raise ValueError("comparison is not the frozen 69-stock industry universe")
    frame = add_losses(frame)
    frames[name] = frame
    record = stock_equal_summary(frame, groups=[]).row(0, named=True)
    summary.append({"candidate": name, "rows": frame.height, "stocks": record["symbols"],
                    "stock_equal_qlike": record["qlike"], "stock_equal_log_mse": record["log_mse"]})
    for path in (run / "manifest.json", run / "predictions.parquet"):
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()

aligned, alignment = align_predictions(frames, keys=KEYS)
names = list(RUNS)
daily = daily_losses(aligned, names)
intraday = aligned.group_by(["trade_date", "session", "time_block"]).agg(
    *[pl.col(f"{name}__qlike").mean() for name in names]
).sort(["trade_date", "session", "time_block"])
tests = []
for left, right in combinations(names, 2):
    difference = intraday[f"{left}__qlike"].to_numpy() - intraday[f"{right}__qlike"].to_numpy()
    tests.append({"left": left, "right": right, "negative_favors": "left", **dm_test(difference, bandwidth=40)})
mcs = model_confidence_set(
    daily.select([f"{name}__qlike" for name in names]).to_numpy(), names,
    size=0.05, reps=5000, block_size=5, seed=42,
)

OUTPUT.mkdir(parents=True, exist_ok=False)
atomic_json(sorted(summary, key=lambda row: row["stock_equal_qlike"]), OUTPUT / "summary.json")
atomic_json(tests, OUTPUT / "dm.json")
atomic_json(mcs, OUTPUT / "mcs.json")
atomic_parquet(daily, OUTPUT / "common_daily_losses.parquet")
atomic_json({
    "asset": "fixed81_industry_pooling_30m_report_v1", "common_sample": alignment,
    "stocks": 69, "industries": 15, "excluded_singleton_stocks": 12,
    "weighting": "losses averaged within stock then equally across stocks",
    "industry_definition": "static reference/instruments.parquet field; industries with at least two fixed81 stocks",
    "industry_augmented": "leave-one-out arithmetic peer mean of preprocessed log RV",
    "dm": "30-minute timepoint cross-sectional mean QLIKE; Bartlett HAC bandwidth 40 bins (5 trading days)",
    "mcs": "daily equal-stock QLIKE; circular 5-day blocks; 5000 draws; seed42; size5%",
    "input_hashes": hashes,
}, OUTPUT / "manifest.json")

lines = [
    "# 固定81行业池化扩展：30分钟 OLS", "",
    "比较只使用至少有两只固定池股票的15个静态行业，共69只股票。所有候选在完全相同的预测键和原生标签上评分；12只单股票行业不进入本实验，避免把无关行业任意合并。", "",
    "|方案|股票等权 QLIKE|股票等权 log-MSE|", "|---|---:|---:|",
]
for row in sorted(summary, key=lambda value: value["stock_equal_qlike"]):
    lines.append(f"|{row['candidate']}|{row['stock_equal_qlike']:.6f}|{row['stock_equal_log_mse']:.6f}|")
lines.extend([
    "", "## 推断", "",
    "5% MCS保留：" + ", ".join(mcs["included"]) + "。",
    "DM结果见 `dm.json`；差值为 left 减 right，负值有利于 left。", "",
    "## 解释边界", "",
    "行业分类是参考表中的静态行业标签，未处理公司跨期行业变化。Industry Augmented使用目标股票之外的同行业平均log-RV；两股票行业的行业变量等于唯一同行股票。",
    "本报告只检验OLS，不据此推断LSTM或其它非线性模型也会得到相同排序。",
])
(OUTPUT / "REPORT.md").write_text("\n".join(lines) + "\n")
print(json.dumps({"output": str(OUTPUT), "common_rows": aligned.height, "mcs": mcs["included"],
                  "ranking": [row["candidate"] for row in sorted(summary, key=lambda value: value["stock_equal_qlike"])]}, ensure_ascii=False))
