# 当前实验生产计划（固定81）

更新：2026-09-15。替代根目录历史《完整实验规划》《生产执行计划》。本文件是计划，不是完成声明。

已验收论文阶段结果见[结果稿](../paper_results/current/README.md)，文档定位见[分类入口](../INDEX.md)。

1. 60分钟10项已全部验收并生成DM/MCS报告，见[60分钟结果](../paper_results/current/RESULTS_60MIN.md)。10分钟 OLS/HAR 三方案和 MLP Universal/Augmented 已全部验收；MLP Universal 五窗混合 batch 候选已组装并整体验收，QLIKE 为 0.315139，MLP Augmented 为 0.320020。优化后 LASSO Single/Universal 正在全量生产。
2. 60分钟已闭环；10分钟继续沿用同键、同标签、股票等权的共同报告及DM/MCS口径。
3. 10分钟下一步为：完成并独立验收 LASSO Single/Universal，然后生成十候选共同样本、DM与MCS报告。生产调度允许 2至3 项独立实验并行；启动前记录已测峰值，没有实测时使用保守估计，合计不得超过 16 GiB。同时只允许一个 MPS 训练；内存约 11.2–11.7 GiB 的 10分钟 Universal LASSO 运行时，只搭配约 1–2 GiB 的轻任务。
4. Fig. 5 和 Fig. 8 已按原文 Eq. (5)-(6) RV水平口径重算。Fig. 5 使用逐股×时段回归和股票等权；Fig. 8 使用全样本股票共同性、股票内 OOS 观测等权和组内股票等权。原 log-RV/按月优先的探索产物保留追溯，不再用于正文结论。
   阶段 B 的唯一日频 RV 基础层已建立并独立验收；日频与三个日内频率已在同 104 个月、Eq. (5)-(6) RV水平口径下完成共同性比较与六月时间块 bootstrap。
5. 再完成论文补充模型、日频与Intraday2Daily、解释性及扩展实验；补充模型必须单独标注来源。RU单独计算验收；无bid/ask不填RU-TC。
   阶段 C 的 Daily2Daily 和 30分钟 Intraday2Daily 同标签输入已验收，OLS/HAR 三方案共12项已全量完成并形成线性尾部审计报告。后续补 MLP，再扩展 10/60 分钟输入；OLS/HAR 的严重 QLIKE 尾部不作事后截尾或删行处理。
6. 每轮完成后另建日期/版本结果快照，更新台账，保留数据与脚本指纹；不静默覆盖论文已引用数值。

所有频率统一固定81、全样本截尾、作者特征与零值规则。保留前视和条件样本说明。不得将旧动态池、保留零值、训练起点不足试产混入比较。

六项核心结论、日频/Intraday2Daily验收以及LSTM→GRN→Transformer预设计见[核心实验补充计划](CORE_PAPER_EXPERIMENTS.md)。这部分是设计清单，尚未全部加入可执行队列。
