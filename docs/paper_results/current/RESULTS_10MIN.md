# 固定81、10分钟：冻结候选比较

共同样本为2,085,481条、81只股票。13个冻结候选的预测键、目标日期和原生标签完全一致，并均已通过独立验收。10分钟下一block XGBoost按研究决定停止测试，不再列为待办；Augmented LASSO因没有可核验的作者入口而留空。

| 候选 | 股票等权QLIKE | 股票等权log MSE | 无交易成本RU (%) |
|---|---:|---:|---:|
| LSTM Universal | 0.311589 | 0.501104 | 3.278842 |
| LSTM Augmented | 0.314761 | 0.500853 | 3.268369 |
| MLP Universal | 0.315139 | 0.507637 | 3.270773 |
| MLP Augmented | 0.320020 | 0.512569 | 3.257536 |
| OLS Augmented | 0.490876 | 0.616410 | 2.706433 |
| OLS Universal | 0.555336 | 0.663184 | 2.508121 |
| HAR Augmented | 0.589426 | 0.675115 | 2.391576 |
| LASSO Universal | 0.649604 | 0.661343 | 2.152410 |
| HAR Universal | 0.677544 | 0.740903 | 2.138480 |
| OLS Single | 0.709440 | 0.648014 | 1.877050 |
| HAR Single | 0.721570 | 0.716333 | 1.925362 |
| LASSO Single | 19.715526 | 0.649108 | -74.048575 |
| SARIMA Single | 1269.629658 | 1.046149 | -5072.113622 |

## 结论与统计检验

LSTM Universal取得最低QLIKE和最高RU；LSTM Augmented取得最低log MSE。它们均优于两项MLP，但QLIKE差距较小，因此正文应使用“当前冻结候选中领先”，而不是泛化为所有可能模型中的绝对最优。

5% MCS保留`lasso_single`、`lstm_universal`、`ols_single`和`sarima_single`。后两类极端候选的入选来自高方差尾部，不表示其平均表现接近LSTM。MCS使用股票内日内先平均、再股票等权的每日损失，循环5日块、5,000次、seed 42。

DM使用每个10分钟时点的截面平均损失差，主Bartlett HAC带宽为120个bin（5个交易日），24/240个bin作敏感性。完整机器可读结果见[`horizon=10`](../../../artifacts/research_v3_author/reports_current/horizon=10/REPORT.md)。

## 限制

结果保留全样本截尾和全历史固定池选择，并仅评价当前与目标RV均非零的条件样本。MLP Universal前三窗使用batch 1024、后两窗使用batch 4096；LSTM两种方案均使用day-layout、sequence length 20、batch 2048，并完成五窗权重恢复与预测复算。
