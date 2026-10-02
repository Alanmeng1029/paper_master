# 30分钟行业池化扩展结果

更新：2026-09-17。本扩展检验静态行业共同信息能否替代市场共同信息，并比较线性模型与LSTM是否得到一致结论。实验只使用固定81股票中行业至少包含两只股票的69只股票，共15个行业；其余12只单例行业股票不参与比较。所有模型在完全一致的592,783个预测键和原生标签上评分。

## 实验设计

- **Market Augmented**：在个股历史log-RV之外加入固定池的市场共同序列。
- **Industry Augmented**：加入目标股票之外的同行业股票平均log-RV，即leave-one-out行业序列，避免目标股票机械进入自身行业因子。
- LSTM沿用论文补充规格：隐藏层128/64、学习率0.001、batch size 1024、最多100 epochs、patience 10、seed 42、验证期250个交易日；五个滚动窗口均在MPS上训练，禁止CPU fallback。
- 评价采用股票等权QLIKE和log-MSE。DM检验先在每个30分钟时点对69只股票的QLIKE取截面均值，再使用Bartlett/Newey-West带宽40；MCS使用股票等权日损失、5日循环块、5,000次抽样和5%显著性水平。

## 五窗口共同样本结果

| 模型 | 股票等权QLIKE | 股票等权log-MSE |
|---|---:|---:|
| Market LSTM Augmented | **0.212756** | **0.330654** |
| Industry LSTM Augmented | 0.214828 | 0.340574 |
| Market OLS Augmented | 0.314846 | 0.429022 |
| Industry OLS Augmented | 0.317803 | 0.433539 |

行业增强LSTM相较行业增强OLS将QLIKE降低约32.4%，说明行业分组下的非线性时序模型具有明显预测价值。不过，行业因子没有替代市场因子：行业增强LSTM的股票等权QLIKE比市场增强LSTM高0.002073。DM检验使用时点截面平均损失，其均值差为0.001878，权重不同于股票等权主表。配对DM统计量为2.481，双侧$p=0.0131$；5% MCS只保留Market LSTM Augmented。OLS也呈相同排序，Market Augmented优于Industry Augmented。

## 逐窗口诊断

| 窗口 | Market LSTM QLIKE | Industry LSTM QLIKE | Industry减Market |
|---:|---:|---:|---:|
| 0 | 0.185295 | 0.186972 | 0.001678 |
| 1 | 0.197234 | 0.205105 | 0.007871 |
| 2 | 0.219740 | 0.224208 | 0.004468 |
| 3 | 0.242716 | **0.238236** | -0.004480 |
| 4 | 0.228313 | **0.226651** | -0.001662 |

行业增强在后两个窗口方向上优于市场增强，但不足以抵消前三个窗口的劣势。这说明行业共同信息的相对价值可能随时期变化；当前实验尚未把这种变化与行业轮动、市场状态或结构突变建立因果联系。

## 可写结论与边界

本扩展支持三个结论。第一，LSTM优势不依赖使用全市场因子；在行业池化样本中，LSTM仍明显优于OLS。第二，当前市场池化完整方案优于行业池化完整方案；由于训练池与输入同时变化，尚不能单独判断行业变量能否替代市场变量。第三，行业信息在部分窗口存在方向改善，因此下一项最有价值的增量检验是将市场和leave-one-out行业序列同时输入同一模型，检验行业因子在控制市场共同性后是否仍有边际信息。

本结果不支持“行业信息无用”，也不支持直接转向GNNHAR。行业标签来自静态参考表，尚未处理跨期行业变化；两股票行业的leave-one-out变量等于唯一同行股票；69股结果不能与81股主表数值直接比较。更换网络架构本身不构成贡献，后续模型必须围绕行业信息相对市场信息的增量假设设计。

## 复算资产

- [正式比较报告](../../../artifacts/research_v3_author/reports_current/industry_lstm_30m/REPORT.md)
- [汇总JSON](../../../artifacts/research_v3_author/reports_current/industry_lstm_30m/summary.json)
- [DM检验](../../../artifacts/research_v3_author/reports_current/industry_lstm_30m/dm.json)
- [MCS结果](../../../artifacts/research_v3_author/reports_current/industry_lstm_30m/mcs.json)
- [行业增强LSTM正式清单](../../../artifacts/research_v3_author/experiments_fixed81_industry_lstm/horizon=30/model=lstm/scheme=industry-augmented/manifest.json)
