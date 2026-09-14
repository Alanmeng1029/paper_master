# 资产状态与隔离规则

> 状态补注（2026-09-13）：30分钟MLP两方案均已完成并独立验收，当前比较为10项。60分钟已出现新预测/分窗产物，不能再按“尚未启动”理解。论文引用以[本次冻结结果](../paper_results/2026-09-13/REPORT.md)为准；下文旧进度文字保留为过程记录。

状态日期：2026-09-13。

| 资产 | 当前状态 | 固定池 baseline 的处理 |
|---|---|---|
| `artifacts/research_v3_author/intervals` | 已完成、已核验的分钟/区间基础层 | **保留并复用** |
| `artifacts/research_v3_author/intervals_by_stock` | 已完成的按股票重分区基础层 | **保留并复用** |
| `reference/trading_calendar.parquet`、`instruments.parquet` | 已完成参考资产 | **保留并复用** |
| `reference/fixed_universe/*` | 全历史流动性候选、固定 81 成员、剔除审计与 manifest | **正式固定池定义，保留并复用** |
| `reference/liquid100_monthly.parquet` | 月度、前 60 日选股的 PIT 扩展名单 | 保留；不得作为固定池名单 |
| `observations_fixed81_zero_flags/horizon=10` | 81只、每只50424网格点；截尾前零标记与包含自身市场序列 | 当前正式观测，约70MiB；尚无模型训练 |
| `observations_fixed81_zero_flags/horizon=30` | 81只、每只16808网格点；新增截尾前零标记，原有数值及市场不变 | 当前正式观测，约25MiB |
| `observations_fixed81_zero_flags/horizon=60` | 81只、每只8404网格点；截尾前零标记与包含自身市场序列 | 当前正式观测，约13MiB；尚无模型训练 |
| `experiments_fixed81_zero_filtered/horizon=30` | OLS/HAR六项、LASSO两项均已全量验收；各696314条预测 | 当前非零条件样本的正式已完成候选 |
| `experiments_fixed81_reviewed` | 旧保留零值协议 | 独立保留作诊断，不混入新比较 |
| `reports_current/horizon=30` | 当前已验收候选的共同样本、DM/MCS及版本清单 | 阶段报告，不代表完整论文结果 |
| `reports_current/commonality` | 三频率adjusted R²、当期非零敏感性、描述统计与PNG/SVG/CSV图表 | 当前可引用图表资产 |
| `experiments_fixed81_zero_filtered_mps` | 30分钟MLP Universal正式输出位置 | 强制Mac GPU；五窗全量及独立验收已完成，Augmented尚未启动 |
| `observations_rust`、`features_rust`、`experiments_rust`、`prepared/` | 已审计的动态试产链路 | **已删除**；旧清单与结果仍可从 Git 历史审计 |
| `GNNHAR/`、`GNNHAR论文详解.md` | 用户未跟踪资产 | 完全不触碰 |

## 已知失效的试产口径

早期动态 Liquid100 的 Universal/Augmented 训练集合没有按固定池或当时已知成员
严格限制；其中部分结果使用了 observation 全宇宙，另一个 OLS 受限基线使用了
“全样本曾入池”集合。两者都不符合新的固定池 baseline，已删除，不应用于任何论文
结果、模型比较或资源外推。其实现与产物清单可从 Git 历史审计，不能复用。

## 当前可复用的结论

- 基础区间层覆盖 2,101 个交易日、82,709,568 行、1,197 只股票；全量迁移核验未见
  重复区间键、空 RV 或负 RV。
- Rust `features_v3` 与独立 Python Oracle 已验证作者的 30 分钟 OLS Augmented、
  LASSO、HAR 特征公式与列顺序。该结论只证明特征函数，不能替代固定池的样本验收。
- 固定池市场已重算并核验；未来模型沿用相同观测和临时Rust特征策略，不能复用旧动态特征。
