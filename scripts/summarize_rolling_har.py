"""Materialize the pre-registered expanding-window HAR baseline summary."""
from __future__ import annotations

from pathlib import Path
import polars as pl

ROOT = Path("artifacts/experiments")
OUTPUT = Path("artifacts/results/rolling_har_baseline_v1")
PERIODS = [
    "2021-01-01_2021-12-31", "2022-01-01_2022-12-31", "2023-01-01_2023-12-31",
    "2024-01-01_2024-12-31", "2025-01-01_2025-12-31", "2026-01-01_2026-08-28",
]
summaries, comparisons = [], []
for period in PERIODS:
    root = ROOT / f"har_{period}"
    summaries.append(pl.read_parquet(root / "summary.parquet").with_columns(pl.lit(period).alias("period")))
    comparisons.append(pl.read_parquet(root / "loss_comparison_hac.parquet").with_columns(pl.lit(period).alias("period")))
summary = pl.concat(summaries).select("period", "scheme", "n", "log_mse", "qlike").sort(["period", "scheme"])
comparison = pl.concat(comparisons).select("period", "left", "right", "n_days", "mean_loss_difference", "hac_t", "hac_pvalue").sort(["period", "left"])
OUTPUT.mkdir(parents=True, exist_ok=True)
summary.write_csv(OUTPUT / "loss_summary.csv")
comparison.write_csv(OUTPUT / "hac_comparison.csv")

lines = [
    "# 第一版滚动样本外 HAR 结果", "",
    "这是 Rust 全量 RV 面板生成后得到的工程验证结果。历史300／500成员表仍为 `unverified_legacy_membership`，因此本文件不能用于论文正式结论。", "",
    "所有 Single、Universal、Augmented 比较均在同一窗口内可训练 Single 的股票集合上评分；`mean_loss_difference > 0` 表示 right 的 Log-MSE 更低。", "",
    "## Log-MSE 与 QLIKE", "", summary.to_pandas().to_markdown(index=False, floatfmt=".6f"), "",
    "## 按交易日聚合的 HAC 比较", "", comparison.to_pandas().to_markdown(index=False, floatfmt=".6f"), "",
    "原始逐样本预测位于 `artifacts/experiments/har_<period>/predictions.parquet`；本摘要只汇总预注册的六个扩展窗口。",
]
(OUTPUT / "rolling_har_baseline_v1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print({"periods": len(PERIODS), "loss_rows": summary.height, "comparison_rows": comparison.height})
