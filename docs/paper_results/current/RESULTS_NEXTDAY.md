# 固定81：次日全天波动预测首轮结果

Daily2Daily 与 30分钟 Intraday2Daily 使用完全一致的 87,388 个预测键和次日全天 RV 标签。所有 20 项候选均通过输入指纹、日频零值掩码、跨日 embargo、模型恢复和预测复算验收。

| 任务 | 模型 | 方案 | 股票等权QLIKE | 股票等权log MSE |
|---|---|---|---:|---:|
| Daily2Daily | MLP | Universal | 0.114043 | 0.189216 |
| Daily2Daily | MLP | Augmented | 0.117196 | 0.191068 |
| Daily2Daily | HAR | Single | 0.128423 | 0.195083 |
| Daily2Daily | OLS | Single | 0.128728 | 0.196620 |
| Daily2Daily | LASSO | Universal | 0.289716 | 0.198432 |
| Daily2Daily | LASSO | Single | 6.211877 | 0.203494 |
| Intraday30m2Daily | MLP | Universal | 0.113661 | 0.185073 |
| Intraday30m2Daily | MLP | Augmented | 0.114846 | 0.190965 |
| Intraday30m2Daily | HAR | 最佳线性方案 Augmented | 119.101113 | 0.267151 |
| Intraday30m2Daily | OLS | 最佳线性方案 Augmented | 153.955917 | 0.264477 |
| Intraday30m2Daily | LASSO | Universal | 720.555558 | 0.266748 |
| Intraday30m2Daily | LASSO | Single | 11549.684967 | 0.298223 |

## 当前判定

MLP 避免了 30分钟 OLS/HAR 的极端低估尾部。与 Daily2Daily 的同方案 MLP 相比，Intraday30m2Daily 的平均 QLIKE 略低：Universal 差值为 0.000361，Augmented 为 0.002260，正值表示日内方案更好。但两项五日带宽 DM 检验的 p 值分别为 0.8588 和 0.6014，五日时间块 bootstrap 95% 区间也都跨过 0。因此目前只能判为方向性改善，不能宣称显著优于日频输入。

市场增强没有改善 MLP：Daily2Daily 与 Intraday30m2Daily 中均是 Universal 更好。当前证据也说明线性模型在保留日内零 RV 的统一样本上不适合直接使用高维日内分解；OLS、HAR和LASSO的巨大 QLIKE 来自少数严重低估尾部，不应与 MLP 的稳定结果混为一谈。

完整 16 项汇总、最差预测、日内零时段分层和配对检验位于 `artifacts/research_v3_author/reports_current/nextday_core_30m/`。MLP 使用作者 128/32 架构、学习率 0.001、patience 10、seed 42、最佳验证权重恢复；执行 batch 4096 是已披露的吞吐适配。

LASSO沿用作者原生的滚动800日、每60日更新口径；其窗口数量与其他模型不同，但预测键相同。LSTM、XGBoost、SHAR 和 HARQ 尚未纳入本表，故这仍不是最终模型排名。
