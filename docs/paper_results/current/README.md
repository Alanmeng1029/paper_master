# 当前论文结果包

更新：2026-09-15。此目录是固定81、预测样本剔除当前与目标零RV的**唯一当前写作入口**。`../2026-09-13/` 和 `../2026-09-14_60m/` 是冻结历史快照，不应再作为当前进度说明。

## 可引用结果

| 频率 | 候选 | 共同样本 | 最低QLIKE | 报告 |
|---|---:|---:|---:|---|
| 30分钟 | 10 | 696,314 | MLP Universal，0.210893 | [结果](RESULTS_30MIN.md) |
| 60分钟 | 12 | 348,252 | LSTM Augmented，0.177562 | [结果](RESULTS_60MIN.md) |
| 10分钟 | 10 | 2,085,481 | MLP Universal，0.315139 | [结果](RESULTS_10MIN.md) |

## 目录

- [FIGURES.md](FIGURES.md)：论文图表、表格、SVG/PNG 和引用边界。
- [ORIGINAL_PAPER_COMPARISON.md](ORIGINAL_PAPER_COMPARISON.md)：原论文结论逐项支持度与可写边界。
- [STATUS.md](STATUS.md)：完成度、运行状态和下一阶段。
- [FULL_EXPERIMENT_MATRIX.md](FULL_EXPERIMENT_MATRIX.md)：逐表、逐图、逐模型和逐方案的原论文完整实验矩阵与缺口。
- [METHOD_AND_PROTOCOL.md](METHOD_AND_PROTOCOL.md)：固定81、特征、标签与评估口径。
- [ASSETS.md](ASSETS.md)：资产保留、历史隔离与清理规则。
- [figures/](figures/)：当前图表、共同性说明和 PNG/SVG。
- [sources/](sources/)：可复算 CSV 和输入指纹 manifest；它与 `figures/` 指向同一不可改写的生产图表资产。
- [RESULTS_10MIN.md](RESULTS_10MIN.md)、[RESULTS_30MIN.md](RESULTS_30MIN.md)、[RESULTS_60MIN.md](RESULTS_60MIN.md)：频率级损失、DM 和 MCS 报告。
- [RESULTS_NEXTDAY.md](RESULTS_NEXTDAY.md)：Daily2Daily 与 10/30/60分钟 Intraday2Daily 的同标签比较。

正文共同性按原文 Eq. (5)-(6)：个股 RV 水平对包含自身的同期固定池算术平均市场 RV 回归的 adjusted R²。旧 log-RV 产物仅保留作为探索历史。
