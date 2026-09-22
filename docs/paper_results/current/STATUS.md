# 当前论文状态与下一步

更新：2026-09-17。本文是当前工作台账；历史 V1/V2 方案只作为可追溯记录，不作为正式结果。

## 已完成并可引用

| 内容 | 状态 | 证据 |
|---|---|---|
| 固定股票池 | 81只，2018-01-02至2026-08-28的全历史固定池 | `reference/fixed_universe/` |
| 三个日内频率观测 | 10、30、60分钟均已生成；零标记、固定池市场序列和清单已核验 | `observations_fixed81_zero_flags/` |
| 唯一日频RV基础层 | 81股×2,101日；239收益、跨频率RV、半方差、RQ、日历与221个填充缺口均已独立验收 | `observations_fixed81_daily/` |
| 30分钟线性实验 | OLS/HAR三方案、LASSO Single/Universal已完成 | `experiments_fixed81_zero_filtered/horizon=30/` |
| 30分钟神经网络 | MLP Universal/Augmented各五窗完成，真实MPS训练且独立验收通过 | `experiments_fixed81_zero_filtered_mps/horizon=30/model=mlp/` |
| 30分钟共同样本报告 | 16项候选、696,314共同预测键、股票等权损失、DM、MCS及RU | `reports_current/horizon=30/` |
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
| Figure 12时段消融 | 60分钟LSTM Augmented同预算重训；去开盘QLIKE恶化0.008358，约为去收盘的3.6倍 | `reports_current/figure12_lstm_ablation/` |
| Figure 7/8日频面板 | 已用现有Daily2Daily OLS的87,388条OOS预测完成，无重训 | `reports_current/figures7_8_daily/` |
| Figure 9/10机制图 | 已读取60分钟Augmented五窗OLS/MLP/LSTM；敏感度、部分依赖和交互指标已生成，无重训 | `reports_current/figures9_10/` |
| Table 4迁移pilot | 16只2021年上市池外股票；60分钟8个可核验候选（OLS Unseen、OLS U/A、LASSO U、MLP/LSTM U/A），含因果截尾、DM/MCS和RU；LSTM Augmented QLIKE最低且RU最高 | `table4_unseen_2021_expanded_60m/` |
| Table 3新增基线 | 三频率SARIMA、30/60分钟XGBoost三方案和10/30/60分钟LSTM均已完成；当前61/68项 | `experiments_fixed81/` |
| Table 3无交易成本RU | 已完成61/68项并经独立代数形式复算 | `reports_current/table3_utility/` |
| Table 6经济价值 | SHAR/HARQ 24项已完成分任务MCS和无交易成本RU，并经独立复算 | `reports_current/nextday_robustness/` |
| 30分钟行业池化扩展 | 69股、15行业；Industry Augmented OLS与LSTM五窗口完成，含严格共同样本、DM和MCS | `reports_current/industry_lstm_30m/` |

当前30分钟已有16项候选，LSTM Augmented/Universal的股票等权QLIKE为0.207424/0.209150，低于MLP Universal的0.210893。
60分钟现有16项候选，LSTM、XGBoost和SARIMA均已加入共同报告并重算DM/MCS/RU。LSTM Augmented的QLIKE为0.177562，当前最低。见[60分钟结果](RESULTS_60MIN.md)。

10分钟现有13项候选并完成共同样本DM/MCS/RU。LSTM Universal QLIKE为0.311589，当前最低；LSTM Augmented和MLP Universal分别为0.314761/0.315139。SARIMA QLIKE为1269.629658，由极端低预测尾部主导，不具备竞争力。

30分钟行业池化扩展使用69只非单例行业股票和592,783个共同预测键。Market/Industry LSTM Augmented的股票等权QLIKE为0.212756/0.214828，行业减市场的DM p=0.0131，5% MCS只保留Market LSTM Augmented；行业LSTM仍明显优于行业OLS。当前证据支持保留市场共同性主线，并把市场与行业变量的联合输入作为后续增量检验，而非直接用行业因子替代市场因子。见[行业池化结果](RESULTS_INDUSTRY_POOLING.md)。

Fig. 5 证据不支持“收盘共同性最高”：10分钟收盘时段排 24/24，30分钟排 8/8，60分钟排 3/4。Fig. 8 中 Augmented 相对 Universal 在所有频率和五分位组均降低 QLIKE，但改善并未随共同性单调上升，因此不支持“市场增强的改善主要由更高共同性解释”。原 `reports_current/commonality/` 中的 Fig. 5/8 为探索性 log-RV/按月优先口径，已被上述两个 corrected 产物取代。

在同一组 104 个月上，日频共同性均值/月度标准差为 0.2428/0.1502，10、30、60分钟分别为 0.4475/0.0678、0.5188/0.0683、0.5290/0.0701。三个“日内减日频”均值差的六月时间块 bootstrap 95% 区间均不含 0，因此支持原文“日内共同性更强、更稳定”。

Daily2Daily 与 30 分钟 Intraday2Daily 已建立完全一致的 87,388 个次日全天 RV 预测键。OLS/HAR 三方案、LASSO Single/Universal 和 MLP Universal/Augmented 共20项均已独立验收。Daily2Daily MLP Universal/Augmented QLIKE 为 0.11404/0.11720，30分钟 Intraday2Daily 为 0.11366/0.11485；日内方案方向上略优，但 DM p 值为 0.8588/0.6014，时间块 bootstrap 区间跨 0，尚不支持显著改善。30分钟 OLS/HAR/LASSO 的巨大尾部与日内零 RV 及线性外推有关。见[次日预测结果](RESULTS_NEXTDAY.md)。

次日LSTM八项均已完成。四种输入的最低QLIKE都来自LSTM Augmented：Daily2Daily、10、30、60分钟分别为0.110451、0.111124、0.109556、0.108330；最低log MSE分别为0.186694、0.184735、0.181975、0.182053。LSTM相对同方案MLP的八组损失均方向改善，log MSE有七组DM显著。三种日内Universal相对Daily2Daily的log MSE均显著改善，Augmented在30/60分钟显著。

Table 5的45项无交易成本RU已按Eq. (21)、SR=0.4、γ=2独立复算通过。10/30/60分钟最高RU均为LSTM Augmented，分别为3.75328%、3.75682%和3.76038%。

次日SHAR/HARQ的日频及10/30/60分钟输入已全部完成。传统日频HARQ Single QLIKE为0.127705；三种日内HARQ最佳QLIKE分别为1.509435、7.054807和6.034042，SHAR日内结果更差。18组配对比较均为日频QLIKE更低，当前不支持原文的SHAR/HARQ日内改善结论。日频ARIMA(1,1,1)的405次拟合全部收敛，但QLIKE为8.027744，存在极端低预测尾部。

论文表图见[冻结结果稿](README.md)，文档定位见[分类入口](../../INDEX.md)。


10/60分钟Intraday2Daily的HAR和OLS三方案共12项已全量验收。三个日内频率的线性规格在log MSE上均显著差于对应Daily2Daily；QLIKE均受少数严重低估尾部主导。完整24项线性报告位于`reports_current/nextday_linear_all/`。

## 当前冻结状态与后续扩展

训练最多同时运行三项独立任务，内存总量上限为16 GiB；只允许一个神经网络占用MPS，避免训练互相争用统一内存。已验收的高吞吐执行配置为batch 4096加float32规范化缓存；每一项完成后独立验证，再写入正式比较报告。

1. Table 3主比较集合冻结为10/30/60分钟的13/16/16项与Daily2Daily的16项；全部已完成共同样本损失、DM/MCS和RU。
2. 10分钟下一block XGBoost三项已按研究决定停止测试，不再列为待办。
3. Table 3四项和Table 5三项Augmented LASSO因无可核验作者入口而留空，不自行构造伪复现。
4. Figure 7–10、Figure 12及Table 4的60分钟16股、8候选扩展pilot已完成并独立验收。当前A股适配的论文主线baseline已可冻结；若继续扩大外推范围，再决定是否将Table 4扩展至10/30分钟和日频。下一block主结果保持冻结。

## 当前限制

- 固定池选择及作者全样本截尾具有前视性质，所有结果均须保留该说明。
- 预测比较仅条件于当前与目标RV非零；共同性主图不使用该标签条件，敏感性仅剔除当期零RV。
- RU可以由已完成预测计算；RU-TC缺少bid/ask数据，不能宣称复现。
- 旧动态池、旧保留零值结果与训练起点不足的试产不混入当前比较。
