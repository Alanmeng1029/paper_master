# 固定81、10分钟：已验收候选比较

共同样本为 2,085,481 条、81 只股票；十个模型的原始键、目标日期和原生标签完全一致，均已通过独立验收。

| 候选 | 股票等权QLIKE | 股票等权log MSE |
|---|---:|---:|
| mlp_universal | 0.315139 | 0.507637 |
| mlp_augmented | 0.320020 | 0.512569 |
| ols_augmented | 0.490876 | 0.616410 |
| ols_universal | 0.555336 | 0.663184 |
| har_augmented | 0.589426 | 0.675115 |
| lasso_universal | 0.649604 | 0.661343 |
| har_universal | 0.677544 | 0.740903 |
| ols_single | 0.709440 | 0.648014 |
| har_single | 0.721570 | 0.716333 |
| lasso_single | 19.715526 | 0.649108 |

## 条件性统计检验

5% MCS 保留 `lasso_single` 和 `mlp_universal`。`lasso_single` 的平均 QLIKE 高达 19.715526，其入选由高方差极端尾部驱动，不表示它的平均预测表现接近 MLP。MCS 使用股票内日内先平均、再股票等权的每日损失，循环 5 日块、5,000 次、seed 42。

DM 使用每个 10 分钟时点的截面平均损失差，主 Bartlett HAC 带宽为 120 个 bin（5 交易日），24/240 个 bin 作敏感性。详细结果保存在 `artifacts/research_v3_author/reports_current/horizon=10/`。

## 限制

保留全样本截尾、全历史固定池选择，且仅评价当前及目标 RV 非零的条件样本。MLP Universal 的前三窗使用 batch 1024，后两窗使用 batch 4096 和 float32 规范化缓存；该混合执行参数已经完整披露并通过整体验收。
