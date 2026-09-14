# 当前论文结果包

更新：2026-09-14。此目录是固定81、预测样本剔除当前与目标零RV的**唯一当前写作入口**。`../2026-09-13/` 和 `../2026-09-14_60m/` 是冻结历史快照，不应再作为当前进度说明。

## 可引用结果

| 频率 | 候选 | 共同样本 | 最低QLIKE | 报告 |
|---|---:|---:|---:|---|
| 30分钟 | 10 | 696,314 | MLP Universal，0.210893 | [结果](RESULTS_30MIN.md) |
| 60分钟 | 10 | 348,252 | MLP Universal，0.180090 | [结果](RESULTS_60MIN.md) |
| 10分钟 | 生产中 | — | — | 十项齐全后生成 |

## 目录

- [FIGURES.md](FIGURES.md)：论文图表、表格、SVG/PNG 和引用边界。
- [ORIGINAL_PAPER_COMPARISON.md](ORIGINAL_PAPER_COMPARISON.md)：原论文结论逐项支持度与可写边界。
- [STATUS.md](STATUS.md)：完成度、运行状态和下一阶段。
- [METHOD_AND_PROTOCOL.md](METHOD_AND_PROTOCOL.md)：固定81、特征、标签与评估口径。
- [ASSETS.md](ASSETS.md)：资产保留、历史隔离与清理规则。
- [figures/](figures/)：当前图表、共同性说明和 PNG/SVG。
- [sources/](sources/)：可复算 CSV 和输入指纹 manifest；它与 `figures/` 指向同一不可改写的生产图表资产。
- [RESULTS_30MIN.md](RESULTS_30MIN.md)、[RESULTS_60MIN.md](RESULTS_60MIN.md)：频率级损失、DM 和 MCS 报告。

共同性为个股 log RV 对包含自身的同期固定池等权市场 log RV 回归的 adjusted R²。主图使用完整预处理观测；`origin_nonzero` 只作为当期零RV敏感性，不使用下一时点标签。
