# 当前实验生产计划（固定81）

更新：2026-09-16。替代根目录历史《完整实验规划》《生产执行计划》。当前主实验已经冻结，本文件只保留后续扩展边界。

已验收论文阶段结果见[结果稿](../paper_results/current/README.md)，文档定位见[分类入口](../INDEX.md)。

1. 10/30/60分钟冻结候选分别为13/16/16项，均已验收并生成共同样本损失、DM、MCS和RU报告；最优QLIKE分别为LSTM Universal 0.311589、LSTM Augmented 0.207424和LSTM Augmented 0.177562。
2. 10分钟下一block XGBoost停止测试，不再进入执行队列或完成率分母之外的补跑计划。
3. 生产调度允许 2至3 项独立实验并行；启动前记录已测峰值，没有实测时使用保守估计，合计不得超过 16 GiB。同时只允许一个 MPS 训练。
4. Fig. 5 和 Fig. 8 已按原文 Eq. (5)-(6) RV水平口径重算。Fig. 5 使用逐股×时段回归和股票等权；Fig. 8 使用全样本股票共同性、股票内 OOS 观测等权和组内股票等权。原 log-RV/按月优先的探索产物保留追溯，不再用于正文结论。
   阶段 B 的唯一日频 RV 基础层已建立并独立验收；日频与三个日内频率已在同 104 个月、Eq. (5)-(6) RV水平口径下完成共同性比较与六月时间块 bootstrap。
5. 次日SHAR/HARQ四种输入共24项、日频ARIMA(1,1,1)，以及Daily2Daily/Intraday2Daily的MLP、LSTM、XGBoost共24项已全量生产并独立验收。Table 5的45项已定义候选已完成统计、DM、MCS和RU。Table 3的SARIMA三频率、30/60分钟XGBoost及10/30/60分钟LSTM已补齐，当前Panel A和RU均为61/68。无bid/ask不填RU-TC。
   阶段 C 的 Daily2Daily 和 10/30/60分钟 Intraday2Daily 同标签输入已验收，OLS/HAR 三方案共24项已全量完成并形成三频率线性尾部审计报告。OLS/HAR 的严重 QLIKE 尾部不作事后截尾或删行处理。
6. 三频率下一block LSTM均已全量验收：10分钟Universal最低QLIKE为0.311589；30/60分钟Augmented最低QLIKE为0.207424/0.177562。
7. 每轮完成后另建日期/版本结果快照，更新台账，保留数据与脚本指纹；不静默覆盖论文已引用数值。

所有频率统一固定81、全样本截尾、作者特征与零值规则。保留前视和条件样本说明。不得将旧动态池、保留零值、训练起点不足试产混入比较。

核心结论与冻结数字见[当前结果总览](../paper_results/current/RESULTS_SUMMARY.md)。GRN、Transformer、机制图和迁移实验仅作为潜在扩展，不自动进入执行队列。
