# 原论文实验矩阵与A股复现完成度

更新：2026-09-16。参照 Zhang, Zhang, Cucuringu & Qian (2024)《Volatility Forecasting with Machine Learning and Intraday Commonality》正文、Table 1–6、Figure 1–12及附录A–D。本文只把“全量生产、独立验收、进入当前报告”的结果记为完成；代码接口、受限试产、旧V2结果和正在训练的窗口均不算完整结果。10分钟下一block XGBoost已停止测试，Augmented LASSO因无可核验作者入口留空，二者均不是活动待办。

## 状态定义与总体进度

| 标记 | 含义 |
|---|---|
| ✅ | 全量生产、独立验收和正式报告均完成 |
| 🟡 | 仅部分频率、模型、方案或面板完成 |
| 🧪 | 已实现或已有试产，但未形成完整可引用结果 |
| ❌ | 尚未实现或尚未运行 |
| ⛔ | 当前数据不能严格复现 |
| ⏹ | 经研究决定停止测试，不进入后续队列 |
| ➖ | 原论文中的概念示意图，不属于实证实验 |

按原论文表格中的“模型×方案×输入频率”统计当前统计损失面板：

| 原论文矩阵 | 原论文单元数 | 当前完成 | 完成率 | 说明 |
|---|---:|---:|---:|---|
| Table 3 Panel A：下一block/日频主模型 | 68 | 61 | 89.7% | 10分钟13项；30分钟16项；60分钟16项；日频16项 |
| Table 3 Panel B：RU | 68 | 61 | 89.7% | 已完成单元均按Eq. (21)复算并独立验收 |
| Table 4 Panel A：未见股票迁移 | 44 | 0 | 0% | 已有60分钟16股扩展pilot，但模型不全、频率不全且固定81市场序列仍沿用主线口径 |
| Table 4 Panel B：RU | 44 | 0 | 0% | 60分钟16股8候选pilot的RU已完成；正式四频率44单元仍未闭合 |
| Table 5 Panel A：Intraday2Daily主模型 | 48 | 45 | 93.8% | 仅三个无可核验入口的Augmented LASSO单元留空 |
| Table 5 Panel B：RU | 48 | 45 | 93.8% | 45个已定义单元完成；三项Augmented LASSO随Panel A留空 |
| Table 6 Panel A：SHAR/HARQ稳健性 | 24 | 24 | 100% | 日频和10/30/60分钟、三方案全部完成 |
| Table 6 Panel B：RU | 24 | 24 | 100% | 无交易成本RU和分任务MCS已生产并独立验收 |

上述“完成”表示A股适配后的实验单元已经闭环，并不表示与论文完全同构。当前使用81只A股、2018-01-02至2026-08-28、60分钟替代美股65分钟、分钟收盘价替代LOBSTER中间价、单seed42替代10种子集成，并沿用作者公开代码优先的0.1%/99.9%全样本截尾协议。固定股票池和全样本截尾均含前视性质。

## 数据、RV与描述统计

| 原论文项目 | 原论文内容 | 当前状态 | A股结果与缺口 |
|---|---|---|---|
| §3.1 / Table 1 | 样本股票及行业构成 | ✅ | 固定81股票的行业表已生成；市场与股票数属于A股适配 |
| §3.2 RV | 1分钟收益平方和、区间RV取对数 | ✅ | 三个日内频率已验收；日频由239个同交易时段相邻收益聚合，不含午休和隔夜 |
| 日频基础层 | 日RV、半方差、RQ | ✅ | 81股×2,101日；正负半方差、RQ、221个填充缺口及跨频率一致性已验收 |
| Figure 1 | 收益和RV的股票间相关性分布 | ✅ | A股相关性PNG/SVG及CSV已完成 |
| Figure 2 | 各股票日度log-RV截面带 | ✅ | 截面均值、25%–75%和5%–95%区间及CSV已完成；正文图标注零RV异常日并保留全范围审计图 |
| Figure 3 | 日内log-RV模式 | ✅ | 10/30/60分钟日内模式已完成 |

## 共同性矩阵

| 原论文项目 | 当前状态 | 已完成内容 | 尚缺内容 |
|---|---|---|---|
| Eq. (5)–(6)共同性定义 | ✅ | RV水平、包含自身的固定池算术平均市场RV、逐股票回归、adjusted R² | 无 |
| Figure 4月度共同性 | ✅ | 10/30/60分钟与日频使用相同104个月；PNG/SVG、月度面板和时间块bootstrap齐全 | 无 |
| Table 2均值和标准差 | 🟡 | 四频率月度均值和标准差完成 | 原表“与VIX相关性”列未做；A股代理变量尚未确定 |
| Figure 5时段共同性 | ✅ | 逐股票×时段回归后股票等权，三频率完成 | 原文结论未复现：A股收盘排名为24/24、8/8、3/4 |
| Figure 7训练方案月度差 | ✅ | OLS的10/30/60分钟与1-day三方案月度ΔQLIKE完成 | 无 |
| Figure 8共同性五分位与预测改善 | ✅ | 10/30/60分钟与1-day已按正式共同性和共同预测键重算 | A股改善幅度不随共同性单调上升，属于结论而非缺口 |
| Appendix A / Table A.1 | ❌ | 无 | VIX、CSI、EPU的A股对应指标、标准化和logistic(commonality)时序回归均未做 |

当前共同性证据支持“日内共同性比日频更强、更稳定”，不支持“收盘共同性最高”，也不支持“Augmented改善主要由更高共同性解释”。

## Table 3：下一block与Daily2Daily主模型

原论文每个频率有17个有效单元：SARIMA Single；HAR、OLS、LASSO、XGBoost各三方案；MLP、LSTM各Universal/Augmented。A股的10/30/60分钟列预测紧接着的下一个日内block；1-day列使用Daily2Daily预测次日全天RV。

| 模型/方案 | 10m下一block | 30m下一block | 60m下一block | Daily2Daily | 当前说明 |
|---|---|---|---|---|---|
| SARIMA Single | ✅ | ✅ | ✅ | ✅ | 日内三频率和日频均已完成405/405拟合与独立验收 |
| HAR Single | ✅ | ✅ | ✅ | ✅ | 全量、独立验收 |
| HAR Universal | ✅ | ✅ | ✅ | ✅ | 全量、独立验收 |
| HAR Augmented | ✅ | ✅ | ✅ | ✅ | 全量、独立验收 |
| OLS Single | ✅ | ✅ | ✅ | ✅ | 全量、独立验收 |
| OLS Universal | ✅ | ✅ | ✅ | ✅ | 全量、独立验收 |
| OLS Augmented | ✅ | ✅ | ✅ | ✅ | 全量、独立验收 |
| LASSO Single | ✅ | ✅ | ✅ | ✅ | 作者固定alpha、滚动800日、60日更新 |
| LASSO Universal | ✅ | ✅ | ✅ | ✅ | 作者固定alpha、滚动800日、60日更新 |
| LASSO Augmented | ❌ | ❌ | ❌ | ❌ | 原论文表中存在；当前预注册计划决定不构造缺少可核验作者入口的伪方案，需最终确认是否继续留空 |
| XGBoost Single | ⏹ | ✅ | ✅ | ✅ | 10分钟停止测试；30/60分钟下一block及Daily2Daily全量验收 |
| XGBoost Universal | ⏹ | ✅ | ✅ | ✅ | 10分钟停止测试；30/60分钟下一block及Daily2Daily全量验收 |
| XGBoost Augmented | ⏹ | ✅ | ✅ | ✅ | 10分钟停止测试；30/60分钟下一block及Daily2Daily全量验收 |
| MLP Universal | ✅ | ✅ | ✅ | ✅ | 作者代码架构；单seed42；10分钟由已验收的不同batch窗口组装 |
| MLP Augmented | ✅ | ✅ | ✅ | ✅ | 全量、独立验收 |
| LSTM Universal | ✅ | ✅ | ✅ | ✅ | 三个日内频率和Daily2Daily均为五窗MPS训练并通过独立权重恢复验收 |
| LSTM Augmented | ✅ | ✅ | ✅ | ✅ | 10/30分钟采用审计的day-layout；权重、归一化统计、掩码和全部预测均独立复验 |

10/30/60分钟冻结候选分别为13、16和16项，共同预测键分别为2,085,481、696,314和348,252。三个频率的最低QLIKE均来自LSTM：10分钟Universal 0.311589，30/60分钟Augmented分别为0.207424/0.177562。10分钟XGBoost未测试，因此结论明确限定于冻结候选集合。

Table 3仍有以下面板缺口：

- **Panel A统计损失**：原论文矩阵缺7个单元；10分钟下一block XGBoost 3个已停止测试，Augmented LASSO 4个按预注册边界留空。
- **MCS标记**：三个日内频率已对13/16/16项冻结候选完成；只在研究者未来主动改变候选集合时才需重算。
- **Panel B经济价值**：已完成61个已验收单元的无交易成本RU；余下7项随Panel A缺口。
- **RU-TC**：当前没有bid/ask和90日中位买卖价差，无法严格复现。

## Figure 9–10：变量重要性与交互

| 原论文项目 | 当前状态 | 尚需完成 |
|---|---|---|
| Figure 9 OLS/MLP/LSTM敏感度 | ✅ | 60分钟Augmented五窗现有权重；LSTM对个股通道敏感度91.4%，当日四时段合计57.0% |
| Figure 10 个股RV×市场RV交互 | ✅ | 部分依赖与差分中的差分已完成；OLS为0，LSTM/MLP约0.74%/5.73%目标标准差，不支持强交互 |
| 神经网络不是过拟合的机制证据 | 🟡 | Figure 9–10、Figure 12与60分钟16股迁移pilot均支持可推广性，但Table 4完整模型和四频率仍缺 |

## Table 4：未见股票迁移

原论文每个频率有11个单元：留出股票自身历史训练的OLS基准，以及OLS/LASSO/XGBoost/MLP/LSTM的Universal和Augmented直接迁移；四频率共44个统计损失单元。

| 内容 | 当前状态 | 说明 |
|---|---|---|
| 固定81外训练/测试股票名单 | 🟡 | 已仅按2021--2023信息冻结16只2021年上市股票，规模与原文Table 4一致，但不是原文美股名单 |
| 无泄漏预处理 | 🟡 | 已补每个测试窗之前历史估计的留出股RV/收益率截尾；固定81市场RV仍保留冻结checkpoint对应的回顾式口径 |
| OLS Unseen基准 | 🟡 | 16只股票、三个后期窗口的60分钟结果已生产 |
| Universal/Augmented迁移 | 🟡 | 60分钟已冻结OLS U/A、LASSO U、MLP U/A和LSTM U/A；连同OLS Unseen共8项，无pooled模型重训 |
| MSE/QLIKE、MCS | 🟡 | 16股60分钟已完成QLIKE、log MSE、DM、块bootstrap、中位数、leave-one-stock-out和当前8候选的5% QLIKE MCS |
| RU | 🟡 | 当前8候选的Eq. (21)无交易成本RU已完成；LSTM Augmented为3.6473% |
| RU-TC | ⛔ | 缺bid/ask |

仓库中的旧V2哈希留出及`run_unseen_stock_e3.py`不满足当前“训练81只、池外真实未见股票、严格无泄漏预处理”的定义，不能计入Table 4。

当前16股扩展pilot位于`table4_unseen_2021_expanded_60m/`。因果留出股截尾口径下，8个可核验候选中LSTM Augmented的股票等权QLIKE最低（0.154747）且RU最高（3.6473%）；LSTM Universal、MLP Universal、MLP Augmented、OLS Augmented、OLS Unseen、OLS Universal和LASSO Universal的QLIKE依次为0.156413、0.159788、0.160385、0.262572、0.506665、1.403423和2.130590。LSTM Augmented在15/16股胜过OLS Unseen；日度配对差-0.366455，DM p=0.0352。OLS/LASSO Universal的高QLIKE由少数严重低估尾部驱动，须与中位数和LOO诊断同时报告。全部591,664条预测、线性模型係数应用、RU和MCS已独立复算通过。因频率和原文模型尚未齐全、市场RV口径仍不是全流程严格PIT，仍不计入正式44单元完成度。

## Table 5：Intraday2Daily主模型

Table 5的标签始终是次日全天RV。每个输入频率有16个有效单元：HAR、OLS、LASSO、XGBoost各三方案，MLP、LSTM各Universal/Augmented。

| 模型/方案 | 10m→Daily | 30m→Daily | 60m→Daily | 缺口 |
|---|---|---|---|---|
| HAR Single/Universal/Augmented | ✅/✅/✅ | ✅/✅/✅ | ✅/✅/✅ | 三个频率均完成 |
| OLS Single/Universal/Augmented | ✅/✅/✅ | ✅/✅/✅ | ✅/✅/✅ | 三个频率均完成 |
| LASSO Single/Universal/Augmented | ✅/✅/❌ | ✅/✅/❌ | ✅/✅/❌ | Augmented三项按当前方案留空 |
| XGBoost Single/Universal/Augmented | ✅/✅/✅ | ✅/✅/✅ | ✅/✅/✅ | 9项全量验收完成 |
| MLP Universal/Augmented | ✅/✅ | ✅/✅ | ✅/✅ | 六项全量验收完成 |
| LSTM Universal/Augmented | ✅/✅ | ✅/✅ | ✅/✅ | 六项全量验收完成；两层128/64、单seed42、batch 4096 |

30分钟MLP Universal的log MSE由Daily2Daily的0.189216降至0.185073，DM p约1.1×10⁻⁶，五日块bootstrap区间为[0.00249, 0.00583]，支持log MSE层面的显著改善；QLIKE仅方向改善且不显著。Augmented MLP的log MSE改善不显著。三频率HAR/OLS的log MSE均显著差于对应Daily2Daily；QLIKE受少数严重低估尾部主导。LASSO在三个频率也未获得稳定改善。

Table 5现已完成45/48个统计损失单元。XGBoost九项、MLP六项和LSTM六项全部完成；所有结果使用相同的87,388个预测键。剩余三项均为当前预注册方案留空的Augmented LASSO。每个频率15项已定义候选的完整排名、两两DM、MCS和无交易成本RU均已完成。线性模型的极端高方差QLIKE使MCS保留大量均值很差的候选，必须与均值、中位数和P90共同解释。10/30/60分钟RU最高均为LSTM Augmented，分别为3.75328%、3.75682%和3.76038%。

## Table 6：SHAR/HARQ稳健性

| 内容 | 当前状态 | 结果 |
|---|---|---|
| Traditional SHAR三方案 | ✅ | 最佳QLIKE为Universal 0.216211 |
| Traditional HARQ三方案 | ✅ | 最佳QLIKE为Single 0.127705 |
| 10m Intraday2Daily SHAR/HARQ三方案 | ✅ | 最佳分别为7.267756/1.509435 |
| 30m Intraday2Daily SHAR/HARQ三方案 | ✅ | 最佳分别为72.410644/7.054807 |
| 60m Intraday2Daily SHAR/HARQ三方案 | ✅ | 最佳分别为33.305909/6.034042 |
| MSE与QLIKE | ✅ | 24/24单元完成并独立验收 |
| 日内对日频DM/bootstrap | ✅ | QLIKE受极端尾部影响；log MSE的18组比较均显著支持日频更好 |
| Table 6的MCS星号 | ✅ | 四个任务均按日频股票等权QLIKE、5日循环块、5000次重采样计算 |
| RU | ✅ | 24项均按Eq. (21)、SR=0.4、gamma=2复算并独立验收 |
| RU-TC | ⛔ | 缺bid/ask |

因此A股证据不支持原论文“日内SHAR/HARQ普遍改善次日预测”的结论。

## Figure 12：次日预测的时段作用

| 原论文项目 | 当前状态 | 尚需完成 |
|---|---|---|
| OLS Augmented逐时段系数 | ✅ | 三频率五窗`beta×sigma_x`标准化系数、PNG/SVG和CSV已完成 |
| 收盘时段是否最重要 | ✅ | 60分钟LSTM Augmented同预算重训：去开盘/收盘/早午后QLIKE分别恶化0.008358/0.002327/0.001436；开盘价值更高 |
| 时段消融的不确定性 | ✅ | 87,388个相同测试键；去开盘相对去收盘的日度配对DM p=7.70e-10，5日块bootstrap区间[0.004393, 0.008241] |

## 评估、经济价值与附录

| 原论文项目 | 当前状态 | 说明 |
|---|---|---|
| MSE与QLIKE公式 | ✅ | 股票内OOS均值后股票等权；当前报告两者均保留 |
| Appendix C / Table C.1 DM | 🟡 | 三个下一block冻结频率、Table 5每频率15项、Table 6及Table 4的60分钟8候选均已完成 |
| MCS | 🟡 | 三个下一block冻结候选、四个次日非线性任务、Table 5、Table 6及Table 4的60分钟8候选已完成 |
| 无交易成本RU | 🟡 | Table 3的61项、Table 5的45项、Table 6的24项及Table 4的60分钟8候选均完成并独立复算 |
| RU-TC | ⛔ | 无bid/ask，不能构造原文90日中位价差 |
| Appendix B.1超参数表 | 🟡 | 参数与来源已审计；MLP采用作者128/32实现，LSTM按论文128/64；XGBoost的Daily2Daily与Intraday2Daily十二项已生产，下一block仍缺 |
| 10种子神经网络集成 | ❌ | 当前固定单seed42，有意偏离；若不补，须作为限制而非完整复现 |
| Appendix B.2 NN 1/2/3层稳健性 | ❌ | MLP/LSTM架构搜索未做，本轮核心完成门槛之外 |
| Appendix D 周/月/年更新频率 | ❌ | 当前只有年度更新；HAR更新频率稳健性未做 |
| 5分钟采样稳健性 | ❌ | 原文仅脚注讨论；当前未做，非核心门槛 |

## 原论文图表逐项状态

| 编号 | 类型 | 当前状态 | 说明 |
|---|---|---|---|
| Table 1 | 行业构成 | ✅ | A股固定81版本完成 |
| Figure 1 | 相关性直方图 | ✅ | 完成 |
| Figure 2 | 日度log-RV截面带 | ✅ | 已完成，含PNG/SVG、CSV、全范围审计图及输入哈希 |
| Figure 3 | 日内模式 | ✅ | 完成 |
| Figure 4 | 月度共同性 | ✅ | 四频率完成 |
| Table 2 | 共同性统计 | 🟡 | 均值/标准差完成，VIX相关列缺失 |
| Figure 5 | 时段共同性 | ✅ | 完成，A股结论与原文相反 |
| Figure 6 | XGBoost概念示意 | ➖ | 非实证实验，可在写作时重绘 |
| Table 3 | 主预测矩阵 | 🟡 | Panel A与无交易成本RU均为61/68 |
| Figure 7 | OLS方案差异 | ✅ | 日频与三个日内面板均完成 |
| Figure 8 | 共同性五分位 | ✅ | 日频与三个日内面板均完成 |
| Figure 9 | 敏感度 | ✅ | 60分钟Augmented OLS/MLP/LSTM五窗，使用现有权重 |
| Figure 10 | 交互 | ✅ | OLS/MLP/LSTM部分依赖与差分中的差分完成 |
| Table 4 | 未见股票 | 🧪 | 60分钟16股8候选扩展pilot的损失、DM/MCS和RU完成，完整模型与四频率未做 |
| Figure 11 | Intraday2Daily概念示意 | ➖ | 非实证实验，可在写作时重绘 |
| Table 5 | Intraday2Daily主矩阵 | 🟡 | Panel A与无交易成本RU均为45/48；三项Augmented LASSO留空；RU-TC不可得 |
| Table 6 | SHAR/HARQ | 🟡 | Panel A、MCS和无交易成本RU均完成；RU-TC因缺bid/ask不可得 |
| Figure 12 | 次日时段系数与消融 | ✅ | 三频率OLS系数及60分钟LSTM核心消融完成；开盘预测价值显著高于收盘 |
| Table A.1 | 共同性驱动因素 | ❌ | 未做 |
| Table B.1 | 超参数 | 🟡 | 规格已记录，部分模型尚未生产且单seed偏离 |
| Table B.2 | NN架构稳健性 | ❌ | 未做 |
| Table C.1 | 完整DM矩阵 | 🟡 | 当前候选部分完成 |
| Table D.1 | 更新频率稳健性 | ❌ | 未做 |

## 已经能够写入论文的结论

1. A股10/30/60分钟日内RV存在明显共同性。
2. 日内共同性显著强于日频且月度变化更稳定。
3. A股不呈现原论文的收盘共同性峰值。
4. 单纯池化训练的效果依赖模型与频率，不能宣称Universal普遍改善。
5. 市场RV改善OLS/HAR，但没有改善MLP；改善幅度也不随共同性单调提高。
6. 次日任务中，LSTM在八组同任务同方案比较的QLIKE和log MSE均低于MLP；其中log MSE有七组DM显著，QLIKE仅10/30/60分钟Augmented三组显著。
7. LSTM的Universal日内输入在10/30/60分钟均显著降低次日log MSE；Augmented在30/60分钟显著，10分钟仅方向改善。QLIKE改善集中在30/60分钟，结论依赖频率与方案。
8. HAR、OLS、LASSO、SHAR和HARQ没有从日内拆分获得稳定的次日预测增益；SHAR/HARQ的log MSE显著更差。
9. Figure 12的标准化OLS系数在三频率上均以开盘首段绝对值最大；60分钟LSTM重训消融进一步显示，去开盘的QLIKE损失约为去收盘的3.6倍，不支持原文“收盘最重要”。
10. Table 5中LSTM Augmented在三个频率同时取得最低QLIKE和最高无交易成本RU，统计改善与经济效用排序一致。

## 仍不能写入论文的结论

1. 神经网络在包含10分钟XGBoost的完整下一block矩阵中是否整体占优；该模型已停止测试，因此不回答。
2. 当前LSTM领先是否能推广到未测试的模型、其它股票池或其它市场。
3. 存在可推广到未见股票的universal volatility mechanism。
4. 开盘优于收盘的结果能否推广到10/30分钟、MLP或其它市场；当前结论限定于60分钟LSTM消融。
5. Table 4完整四频率中模型改善是否都带来更高RU，以及任何扣除交易成本后的RU-TC结论；当前仅60分钟8候选支持该方向。
6. 情绪、市场不确定性或消费者信心驱动A股共同性。
7. 神经网络优势来自特定非线性交互，而不是过拟合。

## 完整补齐顺序

1. **冻结次日非线性结果**：Daily2Daily与三种Intraday2Daily的MLP、LSTM、XGBoost共24项已完成两两DM和分任务MCS。
2. **冻结下一block模型列**：SARIMA三项和10/30/60分钟LSTM六项已完成；10分钟XGBoost三项停止测试。
3. **闭合Table 5统计面板**：当前45/48且完整已定义集合的DM/MCS已完成；确认三个Augmented LASSO继续按预注册边界留空后冻结Panel A。
4. **冻结无交易成本RU**：Table 3的61项、Table 5的45项和Table 6的24项均已生产并独立验收。
5. **处理Augmented LASSO边界**：坚持当前预注册留空并在论文声明，或另立论文公式补充实现；不得混称作者代码复现。
6. **保持统计结论同步**：Table 3/5/6的共同键、MSE、QLIKE、DM、MCS和无交易成本RU均已按冻结集合生成；候选集合不变时不再重算。
7. **完成解释性图**：Figure 9、10已用现有模型完成；Figure 12开盘/收盘/早午后时段的60分钟LSTM重训消融也已完成。
8. **完成Table 4迁移**：冻结池外股票，建立严格无泄漏预处理，先30分钟再扩展三频率和日频。
9. **补低成本图表**：Figure 2及Figure 7/8日频面板均已完成。
10. **最后处理非核心附录**：共同性驱动因素、NN层数稳健性、HAR更新频率；RU-TC保留为数据不可得限制。

GRN和Transformer不是原论文矩阵的一部分。它们应在上述核心证据冻结后作为创新支线，以MLP、LSTM和Intraday2Daily结果为基准开展。

## 当前与历史文档边界

- 本文件、`STATUS.md`、`RESULTS_*.md`、`ORIGINAL_PAPER_COMPARISON.md`和`planning/PRODUCTION_PLAN.md`是当前正式入口。
- `docs/paper_results/2026-09-13/`与`2026-09-14_60m/`是冻结快照，只用于追溯。
- `docs/history/`和旧V1/V2生产计划已经过时。
- `docs/audit/论文实现对照审计.md`明确标记为V2历史审计，其中“日频、Intraday2Daily、SHAR/HARQ、LSTM均未实现”等状态已经过时；方法差异条目仍可作为审计参考，但不能用于判断当前完成度。
