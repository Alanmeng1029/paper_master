# 与原论文结论的逐项对照

更新：2026-09-15。参照《Volatility Forecasting with Machine Learning and Intraday Commonality》。本表只使用固定81、当前与目标RV非零的预测样本，以及主样本共同性回归。30分钟和60分钟各有十项已验收候选；10分钟尚差 LASSO 两项的全量闭环。

| 原论文结论 | 当前证据 | 判定 | 论文中可使用的表述 |
|---|---|---|---|
| 日内RV存在明显共同性 | Eq. (5)-(6) RV水平的全样本股票共同性在10/30/60分钟五分位组均值约为0.23–0.52 | 支持 | “固定81 A股样本中存在明显的日内波动共同性。” |
| 区间越长，日内共同性越强 | 原月度数值使用log RV；Eq. (5)-(6) RV水平的月度序列尚待阶段B重算 | 不能判断 | 不报告跨频率单调结论。 |
| 日内共同性强且稳定，且优于日频共同性 | 没有日频共同性主结果；月度曲线也有明显时变波动 | 不能判断 | 不与原论文的日频数值或稳定性作比较。 |
| 收盘附近共同性最高，且与日内RV模式相反 | Eq. (5)-(6) RV水平逐股×时段回归：收盘时段在10/30/60分钟分别排24/24、8/8、3/4 | 不支持 | “A股样本中未发现原文的收盘共同性峰值。” |
| Augmented 相对 Universal 的改善由股票共同性解释 | Fig. 8 中三频率的 Universal−Augmented 均为正，但没有随共同性五分位单调上升；30/60分钟反而大体下降 | 不支持 | “市场RV特征改善了OLS，但改善幅度不由更高的同期共同性解释。” |
| MLP/神经网络优于线性与树模型 | 30、60分钟中 MLP Universal 的QLIKE最低：0.210893、0.180090，均优于已完成OLS/HAR/LASSO | 部分支持 | “MLP在已完成的线性模型、HAR和LASSO比较中表现最佳。”不能延伸为优于LSTM或XGBoost。 |
| 池化训练（Universal）普遍提高预测 | OLS与HAR的Universal均差于Single；LASSO Universal的QLIKE好于Single，但Single存在极端尾部问题 | 不支持“普遍” | “单纯池化对OLS/HAR未带来改善；LASSO结果受Single尾部QLIKE问题影响。” |
| 加入市场RV（Augmented）普遍提高预测 | OLS、HAR的Augmented在30/60分钟均优于Universal和Single；MLP Augmented略差于Universal，DM不显著；没有Augmented LASSO | 部分支持 | “市场RV显著改善OLS/HAR，但未改善MLP；增益具有模型依赖性。” |
| 神经网络捕捉复杂交互、且不只是过拟合 | 没有特征敏感度、交互分析、多种子或未见股票迁移试验 | 不能判断 | 不作机制或抗过拟合声明。 |
| 在未见股票上仍有效，支持 universal volatility mechanism | 未做训练股票与测试股票分离的迁移实验 | 不能判断 | 不使用“universal mechanism”结论。 |
| SARIMA、XGBoost、LSTM 的完整模型比较支持ML优势 | 三个模型尚未生产 | 不能判断 | 当前表仅列已验收十项候选。 |
| Intraday2Daily 优于传统日频 HAR/SHAR/HARQ | 日频观测、Intraday2Daily、SHAR、HARQ均未完成 | 不能判断 | 不讨论日内信息预测次日日频RV。 |
| 日内到日频预测存在收盘时段效应 | 未估计 Intraday2Daily 时段系数 | 不能判断 | 不讨论收盘时段的重要性。 |
| 经济效用（RU、RU-TC）得到改善 | RU尚未计算；RU-TC缺 bid/ask 数据 | 不能判断 | 不报告经济效用结论。 |

## 已完成频率的预测细节

30分钟：MLP Universal QLIKE 为 0.210893，MLP Augmented 为 0.211596，OLS Augmented 为 0.299948。60分钟对应数值为 0.180090、0.181555、0.271945。故 MLP Universal 在两个已完成频率中均为当前最优；但市场增强并未改善 MLP。

OLS/HAR 的 Augmented 改善在两个频率中方向一致；这支持“市场共同成分对线性模型有预测增益”，但不支持原论文更宽泛的“多数模型均受益”。所有当前预测结论均条件于当前与目标RV非零，且固定池选择与全样本截尾含前视性质，不能直接等同于原论文美股数值。
