# 固定81 A股日内波动率预测：全部实验综合报告

更新：2026-09-16
对照论文：Zhang, Zhang, Cucuringu and Qian, *Volatility Forecasting with Machine Learning and Intraday Commonality*, Journal of Financial Econometrics 22(2), 492-530。原论文公开版本见[Oxford Academic](https://academic.oup.com/jfec/article/22/2/492/7081291)与[arXiv:2202.08962](https://arxiv.org/abs/2202.08962)。

本文档是固定81项目截至当前的**单一综合实验报告**。它按原论文Table 1-6、Figure 1-12及附录A-D的顺序，合并原先分散的共同性、下一block、Daily2Daily、Intraday2Daily、SHAR/HARQ、DM/MCS、RU和图片报告。机器可读CSV/JSON/Parquet与manifest仍作为复算依据，历史快照不参与当前结论。

## 1. 摘要

本研究使用81只A股、2018-01-02至2026-08-28的分钟数据，构造10、30、60分钟及日频实现波动率，考察股票间波动共同性以及Single、Universal、Augmented三种训练方案。与原论文美股结论相比，A股样本同样存在显著而稳定的日内共同性，日内共同性也显著强于日频；但没有复现“收盘共同性最高”“市场增强对多数模型普遍有效”以及“日内SHAR/HARQ优于传统日频输入”等结论。

在冻结的下一block候选中，10分钟由LSTM Universal取得最低QLIKE 0.311589，30和60分钟由LSTM Augmented取得最低QLIKE 0.207424和0.177562。Intraday2Daily任务中，LSTM Augmented在10、30、60分钟均取得最低QLIKE和最高无交易成本RU。LSTM相对MLP的优势方向一致，但统计显著性依赖频率、训练方案和损失函数，不能扩展为“所有神经网络在所有条件下都显著更优”。

## 2. 原论文与A股复现边界

| 项目 | 原论文 | 当前A股实验 | 影响 |
|---|---|---|---|
| 市场与股票 | 标普500高流动性股票，最终93只 | 固定81只A股 | 结论只适用于当前A股池 |
| 样本期 | 2011-07至2021-06 | 2018-01-02至2026-08-28 | 市场制度与冲击期不同 |
| 价格 | LOBSTER中间价 | 分钟收盘价 | 微观结构噪声口径不同 |
| 频率 | 10/30/65分钟、1日 | 10/30/60分钟、1日 | 60分钟替代65分钟 |
| 日频RV | 不含隔夜 | 239个同交易时段相邻收益，不含午休与隔夜 | 与原论文方向一致 |
| 截尾 | 论文正文0.5%/99.5% | 作者公开实现优先的0.1%/99.9%全样本截尾 | 明确方法偏离，且具有前视性质 |
| 股票池 | 完整覆盖筛选 | 全历史固定81 | 固定池选择具有前视性质 |
| 测试样本 | 滚动年度OOS | 五个滚动窗口 | 均保持时间顺序与跨日embargo |
| 神经网络 | 10种子集成 | 单seed 42 | 不宣称复现原论文集成稳健性 |
| 经济价值 | RU与RU-TC | RU完成，RU-TC不可得 | 缺bid/ask及90日中位价差 |

预测比较只保留当前RV与目标RV均非零的共同样本。共同性分析不使用预测标签条件，正文采用Eq. (5)-(6)的RV水平回归：每只股票的RV对包含自身的固定池同期算术平均市场RV回归，再对股票adjusted R-squared等权平均。

## 3. 总体完成度

| 原论文实验 | 原论文单元 | 当前完成 | 状态 | 研究边界 |
|---|---:|---:|---|---|
| Table 3 Panel A：下一block与1-day统计损失 | 68 | 61 | 89.7% | 10分钟XGBoost三项停止；Augmented LASSO四项留空 |
| Table 3 Panel B：RU | 68 | 61 | 89.7% | 与Panel A一致；RU-TC不可得 |
| Table 4：未见股票迁移 | 44 | 0 | 0% | 尚未建立严格池外股票和无泄漏预处理 |
| Table 5：Intraday2Daily | 48 | 45 | 93.8% | 三项Augmented LASSO留空 |
| Table 6：SHAR/HARQ稳健性 | 24 | 24 | 100% | 统计损失、MCS和RU全部完成 |

“留空”不等于运行失败。10分钟下一block XGBoost已经研究决定停止测试；Augmented LASSO没有可核验的作者入口，本项目不自行构造并冒充作者代码复现。

## 4. 数据、RV与描述统计（Table 1，Figure 1-3）

### 4.1 数据基础层

- 固定股票池：81只。
- 日频基础层：81只股票乘2,101个交易日。
- 日内频率：10分钟24个时段、30分钟8个时段、60分钟4个时段。
- 日频基础层同时保存RV、正负半方差与RQ；221个填充缺口及跨频率RV一致性已经验收。
- 预测采用五个滚动OOS窗口；神经网络权重、归一化统计、掩码和预测均独立恢复验证。

Table 1行业构成已覆盖27个行业。数量最多的行业为元器件11只、半导体7只、电气设备6只、通信设备6只，完整表见[行业构成CSV](../../../artifacts/research_v3_author/reports_current/commonality/table_1_sector_composition.csv)。

### 4.2 股票间相关性与日内模式

| 频率 | 平均Pearson RV相关系数 | 平均Spearman RV相关系数 |
|---|---:|---:|
| 10分钟 | 0.172506 | 0.384182 |
| 30分钟 | 0.208434 | 0.460503 |
| 60分钟 | 0.233667 | 0.502227 |

相关性随区间长度增加，方向与原论文一致。Figure 2显示日度log-RV存在明显共同冲击；正文图显式标注2020-02-03的零RV异常，全范围图仅用于审计。Figure 3显示A股日内RV的开盘效应明显。

![Figure 1 股票间相关性](../../../artifacts/research_v3_author/reports_current/commonality/figure_1_pairwise_correlations.png)

![Figure 2 日度log-RV截面](../../../artifacts/research_v3_author/reports_current/figure2_daily_rv/figure_2_daily_log_rv.png)

![Figure 3 日内RV模式](../../../artifacts/research_v3_author/reports_current/commonality/figure_3_diurnal_rv.png)

## 5. 波动共同性（Figure 4-5，Table 2）

### 5.1 月度共同性

| 频率 | 共同月份 | 月度共同性均值 | 月度标准差 | 相对日频均值差 | 六月块bootstrap 95%区间 |
|---|---:|---:|---:|---:|---|
| 10分钟 | 104 | 0.447539 | 0.067779 | 0.204744 | [0.167148, 0.245391] |
| 30分钟 | 104 | 0.518844 | 0.068308 | 0.276050 | [0.239823, 0.314755] |
| 60分钟 | 104 | 0.529022 | 0.070130 | 0.286227 | [0.250835, 0.324893] |
| 日频 | 104 | 0.242794 | 0.150234 | - | - |

三个日内频率相对日频的bootstrap区间均严格大于0，因此A股证据支持“日内共同性更强且月度变化更稳定”。原Table 2的VIX相关列未复现，因为尚未冻结可与VIX严格对应的A股市场不确定性代理。

![Figure 4 日频与日内共同性](../../../artifacts/research_v3_author/reports_current/commonality_daily_intraday/figure_4_daily_intraday_commonality.png)

### 5.2 时段共同性

收盘时段的共同性排名为10分钟24/24、30分钟8/8、60分钟3/4，没有复现原论文“越接近收盘共同性越高”。这不是口径误差：正式版本按RV水平、同期算术平均市场RV和逐股票逐时段回归重算；旧log-RV pooled图已被替代。

![Figure 5 时段共同性](../../../artifacts/research_v3_author/reports_current/slot_commonality_corrected/figure_5_corrected.png)

## 6. 模型、训练方案与评估

模型包括SARIMA、HAR/HAR-D、OLS、LASSO、XGBoost、MLP和LSTM；次日稳健性加入SHAR和HARQ。训练方案为：

- **Single**：每只股票独立训练；
- **Universal**：全部股票池化训练；
- **Augmented**：池化训练并加入市场RV通道。

报告同时保留股票等权QLIKE、股票等权log MSE、DM检验、5% MCS与无交易成本RU。RU按原论文Eq. (21)，使用SR=0.4、gamma=2；完美预测锚点为4%。MCS采用日级股票等权损失、5日循环块、5,000次重采样、seed 42。极端QLIKE不作事后截尾或删行，因此MCS可能保留平均损失很差但方差极大的模型；MCS纳入不能解释为模型获胜。

## 7. Table 3：下一block与Daily2Daily主结果

### 7.1 总体排名

| 频率 | 冻结候选 | 共同样本 | 最低QLIKE | 最低log MSE | 最高RU |
|---|---:|---:|---|---|---|
| 10分钟 | 13 | 2,085,481 | LSTM Universal 0.311589 | LSTM Augmented 0.500853 | LSTM Universal 3.278842% |
| 30分钟 | 16 | 696,314 | LSTM Augmented 0.207424 | LSTM Universal 0.323078 | LSTM Augmented 3.517645% |
| 60分钟 | 16 | 348,252 | LSTM Augmented 0.177562 | LSTM Augmented 0.279026 | LSTM Augmented 3.589965% |
| Daily2Daily | 16 | 87,388 | LSTM Augmented 0.110451 | LSTM Augmented 0.186694 | LSTM Augmented 3.756066% |

![Table 3冻结候选Top 6](../../../artifacts/research_v3_author/reports_current/results_summary/next_block_top6.png)

### 7.2 10分钟冻结候选

| 排名 | 候选 | QLIKE | log MSE | RU (%) |
|---:|---|---:|---:|---:|
| 1 | LSTM Universal | 0.311589 | 0.501104 | 3.278842 |
| 2 | LSTM Augmented | 0.314761 | 0.500853 | 3.268369 |
| 3 | MLP Universal | 0.315139 | 0.507637 | 3.270773 |
| 4 | MLP Augmented | 0.320020 | 0.512569 | 3.257536 |
| 5 | OLS Augmented | 0.490876 | 0.616410 | 2.706433 |
| 6 | OLS Universal | 0.555336 | 0.663184 | 2.508121 |
| 7 | HAR Augmented | 0.589426 | 0.675115 | 2.391576 |
| 8 | LASSO Universal | 0.649604 | 0.661343 | 2.152410 |
| 9 | HAR Universal | 0.677544 | 0.740903 | 2.138480 |
| 10 | OLS Single | 0.709440 | 0.648014 | 1.877050 |
| 11 | HAR Single | 0.721570 | 0.716333 | 1.925362 |
| 12 | LASSO Single | 19.715526 | 0.649108 | -74.048575 |
| 13 | SARIMA Single | 1269.629658 | 1.046149 | -5072.113622 |

10分钟LSTM Universal的QLIKE最低，LSTM Augmented的log MSE最低。两项LSTM与两项MLP非常接近，因此结论限定为“冻结候选中LSTM领先”。10分钟XGBoost没有运行，不能据此声称LSTM优于该频率所有可能树模型。

### 7.3 30与60分钟领先候选

| 频率 | 候选 | QLIKE | log MSE | RU (%) |
|---|---|---:|---:|---:|
| 30分钟 | LSTM Augmented | 0.207424 | 0.323568 | 3.517645 |
| 30分钟 | LSTM Universal | 0.209150 | 0.323078 | 3.511743 |
| 30分钟 | MLP Universal | 0.210893 | 0.327143 | 3.507617 |
| 30分钟 | MLP Augmented | 0.211596 | 0.330027 | 3.507127 |
| 30分钟 | XGBoost Universal | 0.211718 | 0.329704 | 3.507228 |
| 30分钟 | XGBoost Augmented | 0.212308 | 0.333255 | 3.507262 |
| 60分钟 | LSTM Augmented | 0.177562 | 0.279026 | 3.589965 |
| 60分钟 | LSTM Universal | 0.179423 | 0.279242 | 3.584293 |
| 60分钟 | MLP Universal | 0.180090 | 0.283021 | 3.583105 |
| 60分钟 | MLP Augmented | 0.181555 | 0.285322 | 3.579788 |
| 60分钟 | XGBoost Universal | 0.181687 | 0.285418 | 3.580427 |
| 60分钟 | XGBoost Augmented | 0.182391 | 0.290449 | 3.580824 |

30/60分钟神经网络和XGBoost非常接近，但两种LSTM分别占据前两名。Single树模型、线性模型与SARIMA明显落后；LASSO Single和SARIMA的极端低估尾部导致QLIKE及RU恶化。

### 7.4 Daily2Daily候选

| 排名 | 候选 | QLIKE | log MSE | RU (%) |
|---:|---|---:|---:|---:|
| 1 | LSTM Augmented | 0.110451 | 0.186694 | 3.756066 |
| 2 | LSTM Universal | 0.113118 | 0.187588 | 3.748081 |
| 3 | MLP Universal | 0.114043 | 0.189216 | 3.745674 |
| 4 | XGBoost Universal | 0.114744 | 0.194356 | 3.746781 |
| 5 | MLP Augmented | 0.117196 | 0.191068 | 3.733209 |
| 6 | XGBoost Augmented | 0.119858 | 0.217347 | 3.742935 |
| 7 | HAR Single | 0.128423 | 0.195083 | 3.696757 |
| 8 | OLS Single | 0.128728 | 0.196620 | 3.696897 |
| 9 | XGBoost Single | 0.145407 | 0.270936 | 3.691204 |
| 10 | OLS Augmented | 0.192861 | 0.198231 | 3.448717 |
| 11 | HAR Augmented | 0.194043 | 0.198286 | 3.444385 |
| 12 | HAR Universal | 0.194204 | 0.198486 | 3.444376 |
| 13 | OLS Universal | 0.195157 | 0.198354 | 3.440389 |
| 14 | LASSO Universal | 0.289716 | 0.198432 | 3.069914 |
| 15 | LASSO Single | 6.211877 | 0.203494 | -20.536073 |
| 16 | SARIMA Single | 8.027744 | 0.220060 | -27.781630 |

### 7.5 MCS解释

| 任务 | 5% QLIKE MCS保留候选 |
|---|---|
| 10分钟 | LASSO Single、LSTM Universal、OLS Single、SARIMA Single |
| 30分钟 | LASSO Single、LSTM Augmented、LSTM Universal |
| 60分钟 | LASSO Single、LSTM Augmented、LSTM Universal、MLP Augmented、MLP Universal、SARIMA Single |

高方差尾部使部分均值极差模型进入MCS，因此论文正文必须同时报告平均QLIKE、股票中位数/P90、log MSE和RU，而不能把MCS星号单独当成优胜标记。

## 8. Figure 7-8：训练方案与共同性的关系

Figure 7与Figure 8的日频及10/30/60分钟面板均已完成。日频Universal减Augmented的月度平均QLIKE差为0.002358，幅度很小；Single的平均表现受2026-03极端尾部主导。日内Figure 8的Universal减Augmented在15个频率-分位数组合中为正，但改善幅度不随共同性单调上升；日频五分位结果同样无单调关系。因此原论文“更高共同性解释更大Augmented改善”在A股中不成立。

![Figure 7 OLS月度方案差异](../../../artifacts/research_v3_author/reports_current/commonality/figure_7_ols_monthly_delta_qlike.png)

![Figure 8 10分钟共同性五分位](../../../artifacts/research_v3_author/reports_current/figure8_corrected/figure_8_10m.png)

![Figure 8 30分钟共同性五分位](../../../artifacts/research_v3_author/reports_current/figure8_corrected/figure_8_30m.png)

![Figure 8 60分钟共同性五分位](../../../artifacts/research_v3_author/reports_current/figure8_corrected/figure_8_60m.png)

![Figure 7 日频月度方案差异](../../../artifacts/research_v3_author/reports_current/figures7_8_daily/figure_7_daily.png)

![Figure 8 日频共同性五分位](../../../artifacts/research_v3_author/reports_current/figures7_8_daily/figure_8_daily.png)

## 9. Figure 9-10与Table 4：机制和迁移证据

Figure 9在不重训的前提下读取60分钟Intraday2Daily Augmented的五窗OLS/MLP/LSTM模型。LSTM对个股通道的归一化敏感度为91.4%，当日四个日内时段合计57.0%；MLP对个股/市场通道的敏感度为68.7%/31.3%。这支持神经网络会集中使用最近的个股日内信息，但不支持“只有收盘有效”。

Figure 10固定其他变量为训练均值，在市场收盘60分钟RV的10/50/90分位下改变个股收盘RV。OLS的差分中的差分为0；LSTM与MLP的绝对交互强度平均分别仅为训练目标标准差的0.74%和5.73%。因此当前只能说MLP存在小幅局部非线性，LSTM交互很弱；不能把神经网络优势归因于强而稳定的个股×市场交互。

Table 4已扩展到16只固定81池外、2021年上市股票；选股只使用2021--2023年信息，冻结已有pooled模型，在2024-04-10至2026-08-28直接迁移。每个测试窗前历史单独估计留出股RV/收益率截尾的因果口径下，8个可核验候选中LSTM Augmented的股票等权QLIKE最低（0.154747）且RU最高（3.6473%）；LSTM Universal、MLP Universal、MLP Augmented、OLS Augmented、OLS Unseen、OLS Universal和LASSO Universal的QLIKE分别为0.156413、0.159788、0.160385、0.262572、0.506665、1.403423和2.130590。LSTM Augmented在15/16只股优于OLS Unseen，日度配对差-0.366455，DM p=0.0352，5日块bootstrap区间[-0.725326, -0.105711]。OLS/LASSO Universal的均值受少数严重低估尾部影响，须与股票中位数和LOO诊断同时解释。因果与回顾式截尾的LSTM Augmented QLIKE仅相差-0.000587，说明留出股截尾不驱动结论。当前8候选的QLIKE MCS与无交易成本RU均已完成，全部591,664条预测已独立复算通过。但固定81市场RV仍保留冻结checkpoint对应的回顾式口径，且频率与原文模型未齐，因此这仍是扩展pilot，不计入正式44单元完成度。

![Figure 9 模型输入敏感度](../../../artifacts/research_v3_author/reports_current/figures9_10/figure_9_model_sensitivity.png)

![Figure 10 个股与市场RV交互](../../../artifacts/research_v3_author/reports_current/figures9_10/figure_10_own_market_interaction.png)

## 10. Table 5：Intraday2Daily主结果

Table 5所有候选共享87,388个次日全天RV预测键。三个频率各完成15个已定义候选；Augmented LASSO三项留空。

### 10.1 非线性与树模型

| 输入 | LSTM Aug QLIKE | LSTM Uni QLIKE | MLP最佳QLIKE | XGBoost最佳QLIKE | 最佳RU |
|---|---:|---:|---:|---:|---:|
| 10m->Daily | **0.111124** | 0.112571 | 0.113223（Uni） | 0.114449（Uni） | **3.753279%（LSTM Aug）** |
| 30m->Daily | **0.109556** | 0.110698 | 0.113661（Uni） | 0.113750（Uni） | **3.756822%（LSTM Aug）** |
| 60m->Daily | **0.108330** | 0.109776 | 0.117629（Aug） | 0.113906（Uni） | **3.760375%（LSTM Aug）** |

LSTM Augmented在三个频率同时取得最低QLIKE和最高RU。LSTM相对同方案MLP的八组QLIKE和log MSE均方向改善；log MSE七组DM显著，QLIKE显著性集中在10/30/60分钟Augmented三组。

按每个任务六个非线性候选计算的5% MCS：Daily2Daily保留LSTM Augmented与MLP Augmented；10/30分钟保留四个神经网络候选并排除两项XGBoost；60分钟保留LSTM Augmented和两项MLP。

### 10.2 日内输入相对日频输入

- LSTM Universal使用10/30/60分钟输入时，log MSE相对Daily2Daily均显著改善。
- LSTM Augmented在30/60分钟显著改善log MSE，10分钟仅方向改善。
- 30分钟MLP Universal的log MSE由0.189216降至0.185073，DM p约1.1e-6；QLIKE改善不显著。
- HAR、OLS和LASSO没有从日内拆分中获得稳定改善。HAR/OLS的18组同模型同方案比较均显示日频log MSE显著更低。
- 日内线性模型的平均QLIKE被少数极端低预测主导；例如30分钟OLS Augmented的股票等权QLIKE为153.955917，但股票中位数仅0.139584。

## 11. Table 6：SHAR/HARQ稳健性

| 输入 | SHAR最佳方案与QLIKE | HARQ最佳方案与QLIKE | 结论 |
|---|---|---|---|
| Traditional Daily | Universal 0.216211 | Single 0.127705 | HARQ Single为传统基准最优 |
| 10m->Daily | Single 7.267756 | Single 1.509435 | 显著尾部恶化 |
| 30m->Daily | Augmented 72.410644 | Augmented 7.054807 | 显著尾部恶化 |
| 60m->Daily | Augmented 33.305909 | Augmented 6.034042 | 显著尾部恶化 |

Table 6的24/24项统计损失、四个分任务MCS和无交易成本RU均已完成并独立复算。所有18组“日内输入对日频输入”比较的log MSE均显著支持日频方案，因而A股结果不支持原论文“日内SHAR/HARQ普遍改善次日预测”。QLIKE差异受极端尾部主导，DM显著性较弱，但五日块bootstrap全部位于日频更好一侧。

## 12. Figure 12：次日预测的时段作用

OLS Augmented的五窗标准化系数按`beta乘训练输入标准差`计算。三个频率均以个股通道的开盘首段绝对系数最大；收盘段排名分别为10分钟3/24、30分钟2/8、60分钟2/4。

60分钟Intraday2Daily LSTM Augmented进一步完成三组重训消融。完整模型QLIKE为0.108330；移除早午后、收盘、开盘60分钟后分别为0.109766、0.110657和0.116688。去开盘相对完整模型恶化0.008358，是去收盘0.002327的约3.6倍；去开盘与去收盘的日度配对QLIKE差为0.006060，DM p=7.70e-10，5日块bootstrap 95%区间为[0.004393, 0.008241]。在该60分钟LSTM规格中，开盘的增量预测价值显著高于收盘，不支持原论文的收盘主导结论。

![Figure 12 标准化时段系数](../../../artifacts/research_v3_author/reports_current/figure12_nextday_ols/figure_12_standardized_coefficients.png)

![Figure 12 LSTM时段重训消融](../../../artifacts/research_v3_author/reports_current/figure12_lstm_ablation/figure_12_lstm_time_ablation.png)

## 13. 经济价值与交易成本边界

| 面板 | 已完成RU | 当前最高RU | 独立复算 |
|---|---:|---|---|
| Table 3 | 61/68 | Daily2Daily LSTM Augmented 3.756066% | 最大代数差9.09e-13 |
| Table 5 | 45/48 | 60m->Daily LSTM Augmented 3.760375% | 45项通过 |
| Table 6 | 24/24 | Traditional HARQ Single 3.700201% | 最大汇总差1.82e-12 |

RU-TC未计算。原论文使用过去90日完整中位买卖价差模拟线性交易成本，而当前数据没有bid/ask；用成交价波动、手续费假设或固定点差替代会改变定义，因此不作伪复现。

## 14. 行业共同信息扩展

为检验市场共同因子能否被更细的行业共同信息替代，30分钟扩展保留固定81中行业至少含两只股票的69只股票，共15个行业。Industry Augmented对每只目标股票使用leave-one-out同行业平均log-RV，避免目标股票进入自身行业因子；OLS和LSTM均按五个正式滚动窗口训练，并在完全相同的592,783个预测键上与Market Augmented比较。

| 模型 | 股票等权QLIKE | 股票等权log-MSE |
|---|---:|---:|
| Market LSTM Augmented | **0.212756** | **0.330654** |
| Industry LSTM Augmented | 0.214828 | 0.340574 |
| Market OLS Augmented | 0.314846 | 0.429022 |
| Industry OLS Augmented | 0.317803 | 0.433539 |

Industry LSTM相较Industry OLS将QLIKE降低约32.4%，但没有胜过Market LSTM。行业减市场LSTM的时点截面平均QLIKE差为0.001878，DM统计量2.481，双侧$p=0.0131$；5% MCS只保留Market LSTM。逐窗口上，行业LSTM在最后两个窗口方向改善，但前三个窗口的劣势更大。该结果支持继续以市场共同性为主线，并把“市场与行业信息联合输入后，行业是否仍有边际增益”作为下一项可证伪扩展。静态行业标签、单例行业剔除和两股票行业的单一同行变量限制了外推范围。完整口径与资产见[行业池化扩展结果](RESULTS_INDUSTRY_POOLING.md)。

## 15. 与原论文核心结论的对照

| 原论文核心结论 | A股证据 | 判定 |
|---|---|---|
| 日内RV存在强共同性 | 10/30/60分钟月度共同性均值0.448/0.519/0.529 | 支持 |
| 日内共同性比日频更强、更稳定 | 日频均值/标准差0.243/0.150；三个日内差异bootstrap区间均大于0 | 支持 |
| 越接近收盘，共同性越高 | 收盘排名24/24、8/8、3/4 | 不支持 |
| 池化与市场增强普遍改善 | 结果依赖模型和频率；MLP并未稳定受益 | 不支持“普遍” |
| 神经网络优于线性与树模型 | 三个下一block冻结集合及Table 5均由LSTM领先 | 部分支持 |
| 神经网络优势源于复杂交互 | Figure 10中LSTM/MLP交互强度仅0.74%/5.73%目标标准差 | 不支持强交互解释 |
| 未见股票仍有效 | 60分钟16股pilot中LSTM Augmented在15/16股优于OLS Unseen，因果截尾稳健 | 初步支持，尚非完整Table 4 |
| Intraday2Daily优于传统日频模型 | LSTM有条件支持；HAR/OLS/LASSO/SHAR/HARQ不支持 | 条件性支持 |
| 收盘时段对次日预测最重要 | 标准化OLS系数由开盘首段最大；60分钟LSTM去开盘恶化显著大于去收盘 | 不支持 |
| 统计改善带来经济价值 | LSTM在Table 3/5的QLIKE与RU排序基本一致 | 支持无交易成本版本 |

## 16. 当前可写入论文的结论

1. 固定81 A股样本存在显著的日内波动共同性，且日内共同性显著强于日频、月度变化更稳定。
2. A股不呈现原论文的收盘共同性峰值；开盘效应在共同性与次日OLS标准化系数中更突出。
3. Universal和Augmented的效果依赖模型与频率，不能宣称池化或加入市场RV普遍改善预测。
4. LSTM在三个下一block冻结候选中均领先：10分钟Universal最好，30/60分钟Augmented最好。
5. Intraday2Daily中，LSTM Augmented在三个频率同时取得最低QLIKE和最高无交易成本RU。
6. 日内信息对LSTM尤其是Universal方案有条件增益，但对HAR、OLS、LASSO、SHAR和HARQ没有稳定帮助。
7. 极端低估尾部会显著放大QLIKE并扭曲MCS解释，必须联合均值、中位数、P90、log MSE与RU报告。
8. 行业分组下LSTM仍明显优于OLS，但静态行业平均没有替代全市场共同因子；69股共同样本中Market LSTM显著优于Industry LSTM。

## 17. 仍不能写入论文的结论与未完成扩展

- 10分钟LSTM是否优于未测试的下一block XGBoost。
- 神经网络优势是否来自特定非线性交互，而不是过拟合。
- 训练好的Universal/Augmented模型能否无泄漏迁移到池外新股票。
- Figure 12的开盘优势是否可以从60分钟LSTM推广到10/30分钟和MLP。
- 情绪、市场不确定性或消费者信心是否驱动A股共同性。
- 多随机种子、网络层数与更新频率是否不改变当前结论。
- 控制市场共同因子后，行业共同信息是否仍有独立预测增益。
- 任何扣除真实交易成本后的RU-TC结论。

## 18. 图表与复算资产索引

| 原论文项目 | 当前资产 | 状态 |
|---|---|---|
| Table 1 | [行业构成CSV](../../../artifacts/research_v3_author/reports_current/commonality/table_1_sector_composition.csv) | 完成 |
| Figure 1 | [PNG](../../../artifacts/research_v3_author/reports_current/commonality/figure_1_pairwise_correlations.png) / [SVG](../../../artifacts/research_v3_author/reports_current/commonality/figure_1_pairwise_correlations.svg) | 完成 |
| Figure 2 | [PNG](../../../artifacts/research_v3_author/reports_current/figure2_daily_rv/figure_2_daily_log_rv.png) / [SVG](../../../artifacts/research_v3_author/reports_current/figure2_daily_rv/figure_2_daily_log_rv.svg) | 完成 |
| Figure 3 | [PNG](../../../artifacts/research_v3_author/reports_current/commonality/figure_3_diurnal_rv.png) / [SVG](../../../artifacts/research_v3_author/reports_current/commonality/figure_3_diurnal_rv.svg) | 完成 |
| Figure 4/Table 2 | [PNG](../../../artifacts/research_v3_author/reports_current/commonality_daily_intraday/figure_4_daily_intraday_commonality.png) / [CSV](../../../artifacts/research_v3_author/reports_current/commonality_daily_intraday/comparison_summary.csv) | VIX列缺失 |
| Figure 5 | [corrected PNG](../../../artifacts/research_v3_author/reports_current/slot_commonality_corrected/figure_5_corrected.png) | 完成 |
| Table 3 | [10m](../../../artifacts/research_v3_author/reports_current/horizon=10/REPORT.md) / [30m](../../../artifacts/research_v3_author/reports_current/horizon=30/REPORT.md) / [60m](../../../artifacts/research_v3_author/reports_current/horizon=60/REPORT.md) / [RU](../../../artifacts/research_v3_author/reports_current/table3_utility/REPORT.md) | 冻结61项 |
| Figure 7 | [日频](../../../artifacts/research_v3_author/reports_current/figures7_8_daily/figure_7_daily.png) / [日内](../../../artifacts/research_v3_author/reports_current/commonality/figure_7_ols_monthly_delta_qlike.png) | 完成 |
| Figure 8 | [日频](../../../artifacts/research_v3_author/reports_current/figures7_8_daily/figure_8_daily.png) / [三个日内频率](../../../artifacts/research_v3_author/reports_current/figure8_corrected/REPORT.md) | 完成 |
| Table 4 | [60分钟16股扩展pilot](../../../artifacts/research_v3_author/table4_unseen_2021_expanded_60m/REPORT.md) | 扩展pilot完成，正式44单元0/44 |
| Table 5 | [完整45项报告](../../../artifacts/research_v3_author/reports_current/intraday2daily_full/REPORT.md) | 冻结45项 |
| Table 6 | [24项稳健性报告](../../../artifacts/research_v3_author/reports_current/nextday_robustness/REPORT.md) | 完成 |
| Figure 9-10 | [图、CSV与可复算说明](../../../artifacts/research_v3_author/reports_current/figures9_10/REPORT.md) | 已用现有模型完成，无重训 |
| Figure 12 | [系数图](../../../artifacts/research_v3_author/reports_current/figure12_nextday_ols/figure_12_standardized_coefficients.png) / [重训消融图](../../../artifacts/research_v3_author/reports_current/figure12_lstm_ablation/figure_12_lstm_time_ablation.png) / [消融报告](../../../artifacts/research_v3_author/reports_current/figure12_lstm_ablation/REPORT.md) | 60分钟LSTM核心消融完成 |
| 行业池化扩展 | [OLS/LSTM共同样本报告](../../../artifacts/research_v3_author/reports_current/industry_lstm_30m/REPORT.md) | 69股、15行业、五窗口完成 |

## 19. 被合并的原始报告清单

以下报告的有效结论已经并入本文档；它们继续保留用于审计和机器复算：

- `commonality/`、`daily_commonality/`、`commonality_daily_intraday/`：描述统计和共同性；
- `slot_commonality_corrected/`、`figure8_corrected/`、`figures7_8_daily/`、`figures9_10/`、`figure2_daily_rv/`、`figure12_nextday_ols/`、`figure12_lstm_ablation/`：正式图表；
- `horizon=10/30/60/`、`table3_utility/`：Table 3损失、DM、MCS和RU；
- `nextday_ols_30m/`、`nextday_linear_30m/`、`nextday_core_30m/`：首轮30分钟诊断，已被全频率结果吸收；
- `nextday_linear_all/`：三频率HAR/OLS同标签比较；
- `nextday_xgboost/`、`nextday_nonlinear/`：次日XGBoost及非线性模型比较；
- `intraday2daily_full/`：Table 5完整已定义候选；
- `nextday_robustness/`：Table 6 SARIMA、SHAR、HARQ、MCS和RU。

旧`commonality/figure_5_slot_commonality.*`和`figure_8_ols_commonality_quintiles.*`是探索口径，正文必须使用`slot_commonality_corrected/`与`figure8_corrected/`。冻结历史目录`docs/paper_results/2026-09-13/`和`2026-09-14_60m/`只用于追溯，不得与当前数字混用。

## 20. 验收状态

- Table 3 RU：61项独立代数复算通过，最大差异9.09e-13。
- Table 6：24项统计损失、RU、MCS及输入哈希独立验证通过，最大汇总差1.82e-12。
- 固定81评估单元测试：4项全部通过。
- 当前Markdown入口链接检查：无失效链接。
- 所有正式预测均保留输入、脚本、模型、窗口和预测文件指纹；旧试产与动态池结果不进入本文档。
