# 与原论文结论的逐项对照

更新：2026-09-16。参照《Volatility Forecasting with Machine Learning and Intraday Commonality》。本表只使用固定81、当前与目标RV非零的预测样本，以及主样本共同性回归。下一block的10/30/60分钟冻结候选为13/16/16项；次日任务已完成OLS、HAR、LASSO、MLP、LSTM、XGBoost、SARIMA、SHAR和HARQ比较。

| 原论文结论 | 当前证据 | 判定 | 论文中可使用的表述 |
|---|---|---|---|
| 日内RV存在明显共同性 | Eq. (5)-(6) RV水平的全样本股票共同性在10/30/60分钟五分位组均值约为0.23–0.52 | 支持 | “固定81 A股样本中存在明显的日内波动共同性。” |
| 区间越长，日内共同性越强 | 同104个月的月度均值为10分钟0.4475、30分钟0.5188、60分钟0.5290 | 支持 | “在三个日内频率内，共同性随区间长度增加而提高。” |
| 日内共同性强且稳定，且优于日频共同性 | 日频均值0.2428、月度标准差0.1502；日内均值0.4475–0.5290、标准差0.0678–0.0701。日内减日频的六月时间块bootstrap 95% CI均严格大于0 | 支持 | “A股的日内共同性显著强于日频，且月度时变更小。” |
| 收盘附近共同性最高，且与日内RV模式相反 | Eq. (5)-(6) RV水平逐股×时段回归：收盘时段在10/30/60分钟分别排24/24、8/8、3/4 | 不支持 | “A股样本中未发现原文的收盘共同性峰值。” |
| Augmented 相对 Universal 的改善由股票共同性解释 | Fig. 8 中三频率的 Universal−Augmented 均为正，但没有随共同性五分位单调上升；30/60分钟反而大体下降 | 不支持 | “市场RV特征改善了OLS，但改善幅度不由更高的同期共同性解释。” |
| MLP/神经网络优于线性与树模型 | 10分钟LSTM Universal为0.311589；30/60分钟LSTM Augmented为0.207424/0.177562，均在冻结候选中最低 | 部分支持 | “三个日内频率的冻结候选均由LSTM领先。”10分钟未测试XGBoost，因此不外推为全模型全集结论。 |
| 池化训练（Universal）普遍提高预测 | 10分钟OLS/HAR的Universal优于Single，30/60分钟则更差；LASSO Universal均好于Single，但Single存在极端尾部 | 不支持“普遍” | “单纯池化的效果依赖频率和模型，未呈现普遍改善。” |
| 加入市场RV（Augmented）普遍提高预测 | OLS、HAR的Augmented在30/60分钟均优于Universal和Single；MLP Augmented略差于Universal，DM不显著；没有Augmented LASSO | 部分支持 | “市场RV显著改善OLS/HAR，但未改善MLP；增益具有模型依赖性。” |
| 神经网络捕捉复杂交互、且不只是过拟合 | 没有特征敏感度、交互分析、多种子或未见股票迁移试验 | 不能判断 | 不作机制或抗过拟合声明。 |
| 在未见股票上仍有效，支持 universal volatility mechanism | 未做训练股票与测试股票分离的迁移实验 | 不能判断 | 不使用“universal mechanism”结论。 |
| SARIMA、XGBoost、LSTM 的完整模型比较支持ML优势 | 日频和三个日内SARIMA、全部LSTM、Daily2Daily/Intraday2Daily XGBoost及30/60分钟下一block XGBoost均已完成 | 部分支持 | SARIMA明显不具竞争力；LSTM在冻结候选中领先。10分钟下一block XGBoost已停止测试，明确作为研究边界。 |
| Intraday2Daily 优于传统日频 HAR/SHAR/HARQ | MLP Universal/Augmented方向上略优但不显著；SHAR/HARQ的18组日内对日频比较均为日频QLIKE更低，日内线性预测存在严重低估尾部 | 不支持线性模型结论；MLP仅方向性支持 | “MLP使用日内输入的平均损失略低但不显著；HAR、SHAR、HARQ等线性模型未从日内分解中受益。” |
| 日内到日频预测存在收盘时段效应 | 三频率标准化OLS系数均以开盘首段绝对值最大；60分钟LSTM去开盘QLIKE恶化0.008358，去收盘仅0.002327 | 不支持 | “A股样本中，开盘的增量预测价值显著高于收盘。” |
| 经济效用（RU、RU-TC）得到改善 | Table 3已完成61/68项RU，Table 5完成45/48项RU，Table 6完成24/24项RU；RU-TC缺bid/ask数据 | 部分支持 | 可报告无交易成本RU；不报告RU-TC。 |

## 已完成频率的预测细节

10分钟当前以LSTM Universal QLIKE 0.311589领先。30分钟LSTM Augmented/MLP Universal/XGBoost Universal为0.207424/0.210893/0.211718；60分钟对应为0.177562/0.180090/0.181687。市场增强并未稳定改善MLP或XGBoost，也不是所有频率下LSTM的最优方案。

OLS/HAR 的 Augmented 改善在两个频率中方向一致；这支持“市场共同成分对线性模型有预测增益”，但不支持原论文更宽泛的“多数模型均受益”。所有当前预测结论均条件于当前与目标RV非零，且固定池选择与全样本截尾含前视性质，不能直接等同于原论文美股数值。
