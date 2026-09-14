# 当前论文状态与下一步

更新：2026-09-15。本文是当前工作台账；历史 V1/V2 方案只作为可追溯记录，不作为正式结果。

## 已完成并可引用

| 内容 | 状态 | 证据 |
|---|---|---|
| 固定股票池 | 81只，2018-01-02至2026-08-28的全历史固定池 | `reference/fixed_universe/` |
| 三个日内频率观测 | 10、30、60分钟均已生成；零标记、固定池市场序列和清单已核验 | `observations_fixed81_zero_flags/` |
| 唯一日频RV基础层 | 81股×2,101日；239收益、跨频率RV、半方差、RQ、日历与221个填充缺口均已独立验收 | `observations_fixed81_daily/` |
| 30分钟线性实验 | OLS/HAR三方案、LASSO Single/Universal已完成 | `experiments_fixed81_zero_filtered/horizon=30/` |
| 30分钟神经网络 | MLP Universal/Augmented各五窗完成，真实MPS训练且独立验收通过 | `experiments_fixed81_zero_filtered_mps/horizon=30/model=mlp/` |
| 30分钟共同样本报告 | 10项候选、696,314共同预测键、股票等权损失、DM及MCS | `reports_current/horizon=30/` |
| Fig. 5 时段共同性 | 已按 Eq. (5)-(6) 的 RV 水平、算术平均市场RV、逐股×时段回归重算 | `reports_current/slot_commonality_corrected/` |
| Fig. 8 共同性与OLS改善 | 已按全样本股票共同性、股票内OOS观测等权、组内股票等权重算 | `reports_current/figure8_corrected/` |
| 日频与日内共同性 | Eq. (5)-(6) RV水平口径；四频率同104月；六月时间块bootstrap | `reports_current/commonality_daily_intraday/` |

当前30分钟阶段结果中，MLP Universal的股票等权QLIKE为0.210893，OLS Augmented为0.299948。
30分钟MLP Augmented也已验收（QLIKE 0.211596）。60分钟10项均已通过验收并完成共同样本报告：348,252条、81股票，MLP Universal最佳QLIKE为0.180090。见[60分钟结果](RESULTS_60MIN.md)。

10分钟 OLS/HAR 三方案、MLP Universal/Augmented 均已生产和独立验收。MLP Universal 的股票等权 QLIKE 为 0.315139，MLP Augmented 为 0.320020；Universal 暂时领先。MLP Universal 由前三窗 batch 1024 和后两窗 batch 4096 组装，该混合执行参数已按用户决定作为候选保留并完整披露。LASSO Single/Universal 已启动优化后全量生产；完成和验收后才生成正式十候选 DM/MCS 报告。

Fig. 5 证据不支持“收盘共同性最高”：10分钟收盘时段排 24/24，30分钟排 8/8，60分钟排 3/4。Fig. 8 中 Augmented 相对 Universal 在所有频率和五分位组均降低 QLIKE，但改善并未随共同性单调上升，因此不支持“市场增强的改善主要由更高共同性解释”。原 `reports_current/commonality/` 中的 Fig. 5/8 为探索性 log-RV/按月优先口径，已被上述两个 corrected 产物取代。

在同一组 104 个月上，日频共同性均值/月度标准差为 0.2428/0.1502，10、30、60分钟分别为 0.4475/0.0678、0.5188/0.0683、0.5290/0.0701。三个“日内减日频”均值差的六月时间块 bootstrap 95% 区间均不含 0，因此支持原文“日内共同性更强、更稳定”。

Daily2Daily 与 30 分钟 Intraday2Daily 已建立完全一致的 87,388 个次日全天 RV 预测键，OLS/HAR 三方案共12项均已通过特征重建、系数独立重估和预测恢复验收。Daily2Daily OLS 的 Single/Universal/Augmented QLIKE 为 0.1287/0.1952/0.1929，HAR 为 0.1284/0.1942/0.1940；30分钟 Intraday2Daily OLS 为 179.26/392.68/153.96，HAR 为 183.04/322.98/119.10。后者的巨大尾部与日内零 RV 及线性外推有关，当前 OLS/HAR 证据不支持日内输入改善次日预测；LASSO、MLP 和 LSTM 完成前不扩展为整体结论。

论文表图见[冻结结果稿](README.md)，文档定位见[分类入口](../../INDEX.md)。

## 当前生产与下一步

训练最多同时运行三项独立任务，内存总量上限为16 GiB；只允许一个MLP占用MPS，避免两个神经网络互相争用统一内存。10分钟MLP的已验收高吞吐执行配置为batch 4096加float32规范化缓存；每一项完成后独立验证，再写入正式比较报告。

1. 整理并冻结当前完成资产、文档和归档清单；
2. 60分钟十项候选、独立验收与比较报告均已完成；
3. 按[当前生产计划](../../planning/PRODUCTION_PLAN.md)完成10分钟 LASSO 生产验收，并生成十候选共同报告；
4. 每个频率完成后生成共同样本报告；
5. 最后补论文独有模型、日频及Intraday2Daily。

## 当前限制

- 固定池选择及作者全样本截尾具有前视性质，所有结果均须保留该说明。
- 预测比较仅条件于当前与目标RV非零；共同性主图不使用该标签条件，敏感性仅剔除当期零RV。
- RU可以由已完成预测计算；RU-TC缺少bid/ask数据，不能宣称复现。
- 旧动态池、旧保留零值结果与训练起点不足的试产不混入当前比较。
