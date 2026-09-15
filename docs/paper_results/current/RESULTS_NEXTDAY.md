# 固定81：次日全天波动预测首轮结果

Daily2Daily 与三种 Intraday2Daily 使用完全一致的 87,388 个预测键和次日全天 RV 标签。Daily2Daily/30分钟首轮20项核心候选、10/60分钟新增12项HAR/OLS、24项SHAR/HARQ和1项日频ARIMA候选均通过输入指纹、日频零值掩码、跨日 embargo、模型恢复和预测复算验收。

| 任务 | 模型 | 方案 | 股票等权QLIKE | 股票等权log MSE |
|---|---|---|---:|---:|
| Daily2Daily | MLP | Universal | 0.114043 | 0.189216 |
| Daily2Daily | MLP | Augmented | 0.117196 | 0.191068 |
| Daily2Daily | HAR | Single | 0.128423 | 0.195083 |
| Daily2Daily | OLS | Single | 0.128728 | 0.196620 |
| Daily2Daily | LASSO | Universal | 0.289716 | 0.198432 |
| Daily2Daily | LASSO | Single | 6.211877 | 0.203494 |
| Intraday30m2Daily | MLP | Universal | 0.113661 | 0.185073 |
| Intraday30m2Daily | MLP | Augmented | 0.114846 | 0.190965 |
| Intraday30m2Daily | HAR | 最佳线性方案 Augmented | 119.101113 | 0.267151 |
| Intraday30m2Daily | OLS | 最佳线性方案 Augmented | 153.955917 | 0.264477 |
| Intraday30m2Daily | LASSO | Universal | 720.555558 | 0.266748 |
| Intraday30m2Daily | LASSO | Single | 11549.684967 | 0.298223 |

## 当前判定

MLP 避免了 30分钟 OLS/HAR 的极端低估尾部。与 Daily2Daily 的同方案 MLP 相比，Intraday30m2Daily 的平均 QLIKE 略低：Universal 差值为 0.000361，Augmented 为 0.002260，正值表示日内方案更好。但两项五日带宽 DM 检验的 p 值分别为 0.8588 和 0.6014，五日时间块 bootstrap 95% 区间也都跨过 0。因此目前只能判为方向性改善，不能宣称显著优于日频输入。

市场增强没有改善 MLP：Daily2Daily 与 Intraday30m2Daily 中均是 Universal 更好。当前证据也说明线性模型在保留日内零 RV 的统一样本上不适合直接使用高维日内分解；OLS、HAR和LASSO的巨大 QLIKE 来自少数严重低估尾部，不应与 MLP 的稳定结果混为一谈。

完整 16 项汇总、最差预测、日内零时段分层和配对检验位于 `artifacts/research_v3_author/reports_current/nextday_core_30m/`。MLP 使用作者 128/32 架构、学习率 0.001、patience 10、seed 42、最佳验证权重恢复；执行 batch 4096 是已披露的吞吐适配。

Figure 12对三频率OLS Augmented的原始系数作了等价标准化：每个系数乘以对应滚动窗训练输入的标准差，然后汇总五窗。个股通道的开盘首段在10/30/60分钟下均是绝对系数最大的时段；收盘段排名为3/24、2/8和2/4。这不支持原文的“收盘系数最大”，但尚不能代替MLP敏感度和移除时段后重训的预测价值检验。

LASSO沿用作者原生的滚动800日、每60日更新口径；其窗口数量与其他模型不同，但预测键相同。

## 10/30/60分钟线性对照

HAR和OLS的Daily2Daily及三种Intraday2Daily共24项已使用同一组87,388个键完成比较。下表报告每个任务的最低log MSE线性规格：

| 任务 | 最低线性log MSE | 对应方案 |
|---|---:|---|
| Daily2Daily | 0.195083 | HAR Single |
| 10m Intraday2Daily | 0.277133 | OLS Augmented |
| 30m Intraday2Daily | 0.264477 | OLS Augmented |
| 60m Intraday2Daily | 0.252576 | HAR Single |

全部18组“同模型同方案的日频减日内”log MSE差均为负，DM p值均小于0.001，五日块bootstrap区间也全部位于0以下。因此HAR/OLS的线性日内拆分在三个频率上均显著差于Daily2Daily。QLIKE更差，但其均值被少数严重低估主导，因此同时保留股票中位数、P90和log MSE进行解释。完整结果位于`artifacts/research_v3_author/reports_current/nextday_linear_all/`。

## SARIMA、SHAR与HARQ补充

原文日频列所称的SARIMA实际按正文设定为ARIMA(1,1,1)，只定义Single方案。本次81股×5窗共405次拟合全部收敛，独立重拟合及逐日状态恢复误差为0；股票等权QLIKE/log MSE为8.027744/0.220060。其QLIKE受到少数极端低预测主导，不具备竞争力。

| 输入 | SHAR最佳方案QLIKE | HARQ最佳方案QLIKE |
|---|---:|---:|
| Daily2Daily | Universal 0.216211 | Single 0.127705 |
| Intraday10m2Daily | Single 7.267756 | Single 1.509435 |
| Intraday30m2Daily | Augmented 72.410644 | Augmented 7.054807 |
| Intraday60m2Daily | Augmented 33.305909 | Augmented 6.034042 |

SHAR/HARQ使用原文式(25)至(28)：半方差经与RV一致的前向填充、全样本截尾和对数变换；RQ保留水平值，HARQ交互项为`log(RV)×sqrt(RQ)`。Augmented增加已验收的市场HAR波动通道；原文没有定义市场半方差或市场RQ。作者仓库没有对应脚本，因此这些结果标为论文公式补充实现。

所有18组“日内输入减日频输入”比较都显示日频方案QLIKE更低。DM检验因极端尾部而未达到5%显著性，但五日时间块bootstrap区间全部位于“日频更好”一侧。当前A股结果不支持原论文“日内SHAR/HARQ普遍改善次日预测”的结论。完整汇总与配对检验位于`artifacts/research_v3_author/reports_current/nextday_robustness/`。

次日XGBoost九项已完成，且每个频率均为Universal优于Augmented、Augmented优于Single。Universal的QLIKE/log MSE分别为10分钟0.114449/0.187657、30分钟0.113750/0.188130、60分钟0.113906/0.189178。Universal相对Single在两种损失上均显著改善；相对Augmented的log MSE改善也均显著，QLIKE仅30分钟达到5%显著。完整报告位于`reports_current/nextday_xgboost/`。次日LSTM和10/60分钟MLP尚未完成，因此本表仍不是最终模型排名。
