# 当前论文状态与下一步

更新：2026-09-14。本文是当前工作台账；历史 V1/V2 方案只作为可追溯记录，不作为正式结果。

## 已完成并可引用

| 内容 | 状态 | 证据 |
|---|---|---|
| 固定股票池 | 81只，2018-01-02至2026-08-28的全历史固定池 | `reference/fixed_universe/` |
| 三个日内频率观测 | 10、30、60分钟均已生成；零标记、固定池市场序列和清单已核验 | `observations_fixed81_zero_flags/` |
| 30分钟线性实验 | OLS/HAR三方案、LASSO Single/Universal已完成 | `experiments_fixed81_zero_filtered/horizon=30/` |
| 30分钟神经网络 | MLP Universal/Augmented各五窗完成，真实MPS训练且独立验收通过 | `experiments_fixed81_zero_filtered_mps/horizon=30/model=mlp/` |
| 30分钟共同样本报告 | 10项候选、696,314共同预测键、股票等权损失、DM及MCS | `reports_current/horizon=30/` |
| 共同性与描述图 | 三个频率的 adjusted R² 主结果、当期非零敏感性、时段曲线、日内RV、OLS改善图 | `reports_current/commonality/` |

当前30分钟阶段结果中，MLP Universal的股票等权QLIKE为0.210893，OLS Augmented为0.299948。
30分钟MLP Augmented也已验收（QLIKE 0.211596）。60分钟10项均已通过验收并完成共同样本报告：348,252条、81股票，MLP Universal最佳QLIKE为0.180090。见[60分钟结果](RESULTS_60MIN.md)。

10分钟OLS三方案均已生产，各2,085,481条；Single/Universal已独立验收，Augmented待独立验收。MLP Universal已产生五个窗口：前三窗为batch 1024，后两窗为经全量资源验收的batch 4096与float32规范化缓存；后两窗均通过独立验证。该混合batch结果按用户决定作为10分钟MLP Universal候选，batch差异仅作执行参数披露，不排除出比较；合并五窗和整体验证仍是入表前的完整性检查。MLP Augmented五窗已用batch 4096及自适应内存/磁盘缓存完成，2,085,481条预测的独立验收通过，股票等权QLIKE为0.320020、log MSE为0.512569。HAR三项与LASSO两项尚待生产。10分钟报告只会在十项候选齐全后生成。

论文表图见[冻结结果稿](README.md)，文档定位见[分类入口](../../INDEX.md)。

## 当前生产与下一步

训练最多同时运行三项独立任务，内存总量上限为16 GiB；只允许一个MLP占用MPS，避免两个神经网络互相争用统一内存。10分钟MLP的已验收高吞吐执行配置为batch 4096加float32规范化缓存；每一项完成后独立验证，再写入正式比较报告。

1. 整理并冻结当前完成资产、文档和归档清单；
2. 60分钟十项候选、独立验收与比较报告均已完成；
3. 按[当前生产计划](../../planning/PRODUCTION_PLAN.md)完成10分钟剩余验收、HAR/LASSO生产、MLP Universal组装，并生成共同报告；
4. 每个频率完成后生成共同样本报告；
5. 最后补论文独有模型、日频及Intraday2Daily。

## 当前限制

- 固定池选择及作者全样本截尾具有前视性质，所有结果均须保留该说明。
- 预测比较仅条件于当前与目标RV非零；共同性主图不使用该标签条件，敏感性仅剔除当期零RV。
- RU可以由已完成预测计算；RU-TC缺少bid/ask数据，不能宣称复现。
- 旧动态池、旧保留零值结果与训练起点不足的试产不混入当前比较。
