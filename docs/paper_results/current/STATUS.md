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
| 首轮次日预测 | Daily2Daily与30分钟Intraday2Daily的OLS/HAR/LASSO/MLP共20项，同87,388键 | `reports_current/nextday_core_30m/` |
| 次日稳健性模型 | SHAR/HARQ四种输入×三方案共24项；日频ARIMA(1,1,1) Single；全量独立验收 | `reports_current/nextday_robustness/` |
| 60分钟LSTM Universal/Augmented | 各5窗、各348,252条，MPS训练及独立权重恢复验收通过；Augmented的QLIKE/log MSE最低，为0.177562/0.279026 | `experiments_fixed81/model=lstm/` |
| 三频率次日线性比较 | Daily2Daily与10/30/60分钟Intraday2Daily的OLS/HAR共24项，同87,388键 | `reports_current/nextday_linear_all/` |
| 次日XGBoost | Daily2Daily与Intraday2Daily三频率×三方案共12项，同87,388键；全部独立验收 | `reports_current/nextday_xgboost/` |
| 次日非线性模型 | MLP、LSTM、XGBoost的Universal/Augmented共24项全部完成；两两DM与分任务MCS已生成 | `reports_current/nextday_nonlinear/` |
| Intraday2Daily完整面板 | 三频率各15项已定义候选，共45项；完整排名、两两DM、MCS和无交易成本RU已独立验收 | `reports_current/intraday2daily_full/` |
| Figure 2日度log-RV | 81股截面均值及5/25/75/95分位数；零RV异常日显式标注并保留全范围图 | `reports_current/figure2_daily_rv/` |
| Figure 12时段系数 | OLS Augmented三频率的五窗标准化系数；开盘首段绝对值最大 | `reports_current/figure12_nextday_ols/` |

当前30分钟阶段结果中，MLP Universal的股票等权QLIKE为0.210893，OLS Augmented为0.299948。
30分钟MLP Augmented也已验收（QLIKE 0.211596）。60分钟现有12项候选：原10项共同报告已闭环，LSTM Universal和Augmented也已通过全量验收。LSTM Augmented的QLIKE为0.177562，当前最低；加入LSTM后的DM/MCS尚需重算。见[60分钟结果](RESULTS_60MIN.md)。

10分钟十项候选已全部生产、独立验收并完成共同样本 DM/MCS 报告。MLP Universal 的股票等权 QLIKE 为 0.315139，MLP Augmented 为 0.320020；Universal 领先。LASSO Universal 为 0.649604，LASSO Single 为 19.715526，后者的高方差尾部导致它虽进入 5% MCS，但平均损失并不具备竞争力。MLP Universal 由前三窗 batch 1024 和后两窗 batch 4096 组装，混合执行参数已完整披露。

Fig. 5 证据不支持“收盘共同性最高”：10分钟收盘时段排 24/24，30分钟排 8/8，60分钟排 3/4。Fig. 8 中 Augmented 相对 Universal 在所有频率和五分位组均降低 QLIKE，但改善并未随共同性单调上升，因此不支持“市场增强的改善主要由更高共同性解释”。原 `reports_current/commonality/` 中的 Fig. 5/8 为探索性 log-RV/按月优先口径，已被上述两个 corrected 产物取代。

在同一组 104 个月上，日频共同性均值/月度标准差为 0.2428/0.1502，10、30、60分钟分别为 0.4475/0.0678、0.5188/0.0683、0.5290/0.0701。三个“日内减日频”均值差的六月时间块 bootstrap 95% 区间均不含 0，因此支持原文“日内共同性更强、更稳定”。

Daily2Daily 与 30 分钟 Intraday2Daily 已建立完全一致的 87,388 个次日全天 RV 预测键。OLS/HAR 三方案、LASSO Single/Universal 和 MLP Universal/Augmented 共20项均已独立验收。Daily2Daily MLP Universal/Augmented QLIKE 为 0.11404/0.11720，30分钟 Intraday2Daily 为 0.11366/0.11485；日内方案方向上略优，但 DM p 值为 0.8588/0.6014，时间块 bootstrap 区间跨 0，尚不支持显著改善。30分钟 OLS/HAR/LASSO 的巨大尾部与日内零 RV 及线性外推有关。见[次日预测结果](RESULTS_NEXTDAY.md)。

次日LSTM八项均已完成。四种输入的最低QLIKE都来自LSTM Augmented：Daily2Daily、10、30、60分钟分别为0.110451、0.111124、0.109556、0.108330；最低log MSE分别为0.186694、0.184735、0.181975、0.182053。LSTM相对同方案MLP的八组损失均方向改善，log MSE有七组DM显著。三种日内Universal相对Daily2Daily的log MSE均显著改善，Augmented在30/60分钟显著。

Table 5的45项无交易成本RU已按Eq. (21)、SR=0.4、γ=2独立复算通过。10/30/60分钟最高RU均为LSTM Augmented，分别为3.75328%、3.75682%和3.76038%。

次日SHAR/HARQ的日频及10/30/60分钟输入已全部完成。传统日频HARQ Single QLIKE为0.127705；三种日内HARQ最佳QLIKE分别为1.509435、7.054807和6.034042，SHAR日内结果更差。18组配对比较均为日频QLIKE更低，当前不支持原文的SHAR/HARQ日内改善结论。日频ARIMA(1,1,1)的405次拟合全部收敛，但QLIKE为8.027744，存在极端低预测尾部。

论文表图见[冻结结果稿](README.md)，文档定位见[分类入口](../../INDEX.md)。


10/60分钟Intraday2Daily的HAR和OLS三方案共12项已全量验收。三个日内频率的线性规格在log MSE上均显著差于对应Daily2Daily；QLIKE均受少数严重低估尾部主导。完整24项线性报告位于`reports_current/nextday_linear_all/`。

## 当前生产与下一步

训练最多同时运行三项独立任务，内存总量上限为16 GiB；只允许一个神经网络占用MPS，避免训练互相争用统一内存。已验收的高吞吐执行配置为batch 4096加float32规范化缓存；每一项完成后独立验证，再写入正式比较报告。

1. 整理并冻结当前完成资产、文档和归档清单；
2. 60分钟原十项候选及两项LSTM均已闭环，共12项，待重算DM/MCS；
3. 10分钟十项候选与共同报告已完成，阶段 A 闭环；
4. 每个频率完成后生成共同样本报告；
5. 次日 LASSO、MLP、LSTM、XGBoost、SARIMA、SHAR/HARQ及三频率HAR/OLS已完成；Table 5全候选统计和RU已完成，下一步补Table 3的10/30分钟LSTM与下一block XGBoost。

## 当前限制

- 固定池选择及作者全样本截尾具有前视性质，所有结果均须保留该说明。
- 预测比较仅条件于当前与目标RV非零；共同性主图不使用该标签条件，敏感性仅剔除当期零RV。
- RU可以由已完成预测计算；RU-TC缺少bid/ask数据，不能宣称复现。
- 旧动态池、旧保留零值结果与训练起点不足的试产不混入当前比较。
