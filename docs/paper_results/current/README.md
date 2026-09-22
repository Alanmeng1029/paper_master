# 当前论文结果包

更新：2026-09-17。此目录是固定81、预测样本剔除当前与目标零RV的**唯一当前写作入口**。`../2026-09-13/` 和 `../2026-09-14_60m/` 是冻结历史快照，不应再作为当前进度说明。

## 可引用结果

[按论文Figure 1–12 / Table 1–6整理的详细图册](../../../artifacts/research_v3_author/paper_results_detailed/REPORT.md)是当前排版与逐图分析入口；[全部实验综合报告](ALL_EXPERIMENT_REPORT.md)保留完整实验审计，[结果总览](RESULTS_SUMMARY.md)保留为精简版。主比较集合已冻结：10分钟下一block XGBoost停止测试，Augmented LASSO因无可核验作者入口保持空白，不再作为活动待办。

| 频率 | 候选 | 共同样本 | 最低QLIKE | 报告 |
|---|---:|---:|---:|---|
| 30分钟 | 16 | 696,314 | LSTM Augmented，0.207424 | [结果](RESULTS_30MIN.md) |
| 60分钟 | 16 | 348,252 | LSTM Augmented，0.177562 | [结果](RESULTS_60MIN.md) |
| 10分钟 | 13 | 2,085,481 | LSTM Universal，0.311589 | [结果](RESULTS_10MIN.md) |

## 目录

- [详细图册](../../../artifacts/research_v3_author/paper_results_detailed/REPORT.md)：唯一Markdown报告，内嵌Table 1–6全文，并包含与原论文编号对齐的12张PNG/SVG图、真实时间轴、label、图例和逐项分析；CSV仅用于复算。
- [FIGURES.md](FIGURES.md)：论文图表、表格、SVG/PNG 和引用边界。
- [ALL_EXPERIMENT_REPORT.md](ALL_EXPERIMENT_REPORT.md)：按原论文Table 1-6、Figure 1-12与附录结构合并的全部实验报告。
- [RESULTS_SUMMARY.md](RESULTS_SUMMARY.md)：Table 3/5/6完成度、最优模型和当前可写结论。
- [ORIGINAL_PAPER_COMPARISON.md](ORIGINAL_PAPER_COMPARISON.md)：原论文结论逐项支持度与可写边界。
- [STATUS.md](STATUS.md)：完成度、运行状态和下一阶段。
- [FULL_EXPERIMENT_MATRIX.md](FULL_EXPERIMENT_MATRIX.md)：逐表、逐图、逐模型和逐方案的原论文完整实验矩阵与缺口。
- [METHOD_AND_PROTOCOL.md](METHOD_AND_PROTOCOL.md)：固定81、特征、标签与评估口径。
- [ASSETS.md](ASSETS.md)：资产保留、历史隔离与清理规则。
- [figures/](figures/)：早期共同性生产资产的只读入口；正文采用的跨目录图表以[FIGURES.md](FIGURES.md)中的明确链接为准。
- [sources/](sources/)：与`figures/`相同的只读生产资产入口；机器可读数据和输入指纹按[FIGURES.md](FIGURES.md)定位。
- [RESULTS_10MIN.md](RESULTS_10MIN.md)、[RESULTS_30MIN.md](RESULTS_30MIN.md)、[RESULTS_60MIN.md](RESULTS_60MIN.md)：频率级损失、DM 和 MCS 报告。
- [RESULTS_NEXTDAY.md](RESULTS_NEXTDAY.md)：Daily2Daily 与 10/30/60分钟 Intraday2Daily 的同标签比较。
- [RESULTS_INDUSTRY_POOLING.md](RESULTS_INDUSTRY_POOLING.md)：30分钟69股市场与行业增强OLS/LSTM的严格共同样本扩展。
- `reports_current/table3_utility/`：Table 3已完成61项的无交易成本RU及独立复算。

正文共同性按原文 Eq. (5)-(6)：个股 RV 水平对包含自身的同期固定池算术平均市场 RV 回归的 adjusted R²。旧 log-RV 产物仅保留作为探索历史。
