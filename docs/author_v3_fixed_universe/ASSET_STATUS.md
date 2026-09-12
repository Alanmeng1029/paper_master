# 资产状态与隔离规则

状态日期：2026-09-12。

| 资产 | 当前状态 | 固定池 baseline 的处理 |
|---|---|---|
| `artifacts/research_v3_author/intervals` | 已完成、已核验的分钟/区间基础层 | **保留并复用** |
| `artifacts/research_v3_author/intervals_by_stock` | 已完成的按股票重分区基础层 | **保留并复用** |
| `reference/trading_calendar.parquet`、`instruments.parquet` | 已完成参考资产 | **保留并复用** |
| `reference/fixed_universe/*` | 全历史流动性候选、固定 81 成员、剔除审计与 manifest | **正式固定池定义，保留并复用** |
| `reference/liquid100_monthly.parquet` | 月度、前 60 日选股的 PIT 扩展名单 | 保留；不得作为固定池名单 |
| `observations_rust` | 动态 Liquid100 试产 observation，市场列依赖动态名单 | 保留作诊断；**不得作为固定池正式输入** |
| `features_rust` | 动态池 HAR 特征试产 | 保留；**不得作为固定池正式特征** |
| `experiments_rust` | 动态池 HAR 诊断预测 | 保留；**不得作为正式研究结论** |
| `prepared/`、旧 Python 预测 | 早期 Python 管线验证 | 保留至固定池验收完成；不可作为正式输入 |
| `GNNHAR/`、`GNNHAR论文详解.md` | 用户未跟踪资产 | 完全不触碰 |

## 已知失效的试产口径

早期动态 Liquid100 的 Universal/Augmented 训练集合没有按固定池或当时已知成员
严格限制；其中部分结果使用了 observation 全宇宙，另一个 OLS 受限基线使用了
“全样本曾入池”集合。两者都不符合新的固定池 baseline，也不应用于任何论文结果、
模型比较或资源外推。它们保留是为了审计和回归测试，而不是为了复用。

## 当前可复用的结论

- 基础区间层覆盖 2,101 个交易日、82,709,568 行、1,197 只股票；全量迁移核验未见
  重复区间键、空 RV 或负 RV。
- Rust `features_v3` 与独立 Python Oracle 已验证作者的 30 分钟 OLS Augmented、
  LASSO、HAR 特征公式与列顺序。该结论只证明特征函数，不能替代固定池的样本验收。
- 固定池建立后必须重新计算市场序列并重新产生所有正式特征和预测。
