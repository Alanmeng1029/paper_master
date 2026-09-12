"""Render a compact, reproducible report from completed HAR/OLS predictions."""
from __future__ import annotations

from pathlib import Path

import polars as pl


ROOT = Path("artifacts/research_v2")


def markdown_table(frame: pl.DataFrame) -> str:
    names = frame.columns
    lines = ["| " + " | ".join(names) + " |", "| " + " | ".join(["---"] * len(names)) + " |"]
    for row in frame.iter_rows():
        lines.append("| " + " | ".join("" if value is None else str(value) for value in row) + " |")
    return "\n".join(lines)


def main() -> None:
    predictions = pl.scan_parquet(str(ROOT / "experiments/pool=*/horizon=*/model=*/scheme=*/test_year=*/predictions.parquet"))
    completed = predictions.filter(pl.col("model").is_in(["har", "ols"]))
    annual = (completed.group_by("pool", "horizon_minutes", "model", "scheme", "test_year")
              .agg(pl.len().alias("n"), pl.col("log_mse").mean().alias("log_mse"), pl.col("qlike").mean().alias("qlike"))
              .collect())
    annual.write_csv(ROOT / "reports/linear_annual_summary.csv")
    full_years = annual.filter(pl.col("test_year") <= 2025)
    primary = (full_years.group_by("pool", "horizon_minutes", "model", "scheme")
               .agg(pl.col("n").sum().alias("n"), pl.col("log_mse").mean().alias("mean_annual_log_mse"),
                    pl.col("qlike").mean().alias("mean_annual_qlike"))
               .sort("pool", "horizon_minutes", "model", "scheme"))
    primary.write_csv(ROOT / "reports/linear_primary_summary.csv")
    tails = (completed.filter(pl.col("test_year") <= 2025)
             .group_by("pool", "horizon_minutes", "model", "scheme")
             .agg(pl.col("qlike").quantile(.95).alias("qlike_p95"), pl.col("qlike").quantile(.99).alias("qlike_p99"),
                  pl.col("qlike").max().alias("qlike_max"), (pl.col("qlike") > 1000).mean().alias("share_qlike_gt_1000"))
             .sort("pool", "horizon_minutes", "model", "scheme").collect())
    tails.write_csv(ROOT / "reports/linear_tail_diagnostics.csv")
    formatted = primary.with_columns(pl.col("mean_annual_log_mse").round(6), pl.col("mean_annual_qlike").round(6))
    report = """# research_v2 线性模型主结果

本表只汇总完整年度2022—2025。所有预测来自 `features_rust`，训练随机种子固定为42。QLIKE和Log-MSE按年度先等权，再跨年度平均；2026为截至数据末日的年内结果，保留在CSV中但不并入主表。

""" + markdown_table(formatted) + "\n\nQLIKE不裁剪极端预测；尾部诊断见 `linear_tail_diagnostics.csv`。原始年度汇总：`linear_annual_summary.csv`；主表数据：`linear_primary_summary.csv`。\n"
    (ROOT / "reports/线性模型主结果.md").write_text(report, encoding="utf-8")
    print({"annual_rows": annual.height, "primary_rows": primary.height})


if __name__ == "__main__":
    main()
