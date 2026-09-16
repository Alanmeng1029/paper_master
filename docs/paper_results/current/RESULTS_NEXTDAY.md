# 固定81：次日全天波动预测冻结结果

Daily2Daily 与三种 Intraday2Daily 使用完全一致的 87,388 个预测键和次日全天 RV 标签。Daily2Daily/30分钟首轮20项核心候选、10/60分钟新增12项HAR/OLS、24项SHAR/HARQ、1项日频ARIMA，以及24项MLP/LSTM/XGBoost非线性候选均通过输入指纹、日频零值掩码、跨日 embargo、模型恢复和预测复算验收。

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

Figure 12对三频率OLS Augmented的原始系数作了等价标准化：每个系数乘以对应滚动窗训练输入的标准差，然后汇总五窗。个股通道的开盘首段在10/30/60分钟下均是绝对系数最大的时段；收盘段排名为3/24、2/8和2/4。60分钟LSTM Augmented重训消融进一步显示：移除开盘/收盘/早午后时段使QLIKE分别恶化0.008358/0.002327/0.001436；去开盘相对去收盘的日度配对DM p值为7.70e-10，5日块bootstrap区间为[0.004393, 0.008241]。因此在60分钟LSTM下，开盘的增量预测价值显著高于收盘。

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

Daily2Daily与Intraday2Daily XGBoost共12项已完成，且每种输入均为Universal优于Augmented、Augmented优于Single。Universal的日频QLIKE/log MSE为0.114744/0.194356，10、30、60分钟日内输入分别为0.114449/0.187657、0.113750/0.188130、0.113906/0.189178。九组日内相对日频的log MSE改善均通过DM检验；QLIKE改善在Single和Augmented显著，在Universal仅有方向改善。完整报告位于`reports_current/nextday_xgboost/`。

## 非线性模型完整比较

MLP、LSTM和XGBoost的Universal/Augmented在Daily2Daily及三种Intraday2Daily上共24项均已完成，且完全共享87,388个预测键。每个任务的最低损失如下：

| 输入 | 最低QLIKE | 最低log MSE |
|---|---|---|
| Daily2Daily | LSTM Augmented 0.110451 | LSTM Augmented 0.186694 |
| 10m Intraday2Daily | LSTM Augmented 0.111124 | LSTM Universal 0.184735 |
| 30m Intraday2Daily | LSTM Augmented 0.109556 | LSTM Universal 0.181975 |
| 60m Intraday2Daily | LSTM Augmented 0.108330 | LSTM Augmented 0.182053 |

LSTM在八组“同任务、同方案”的比较中，QLIKE和log MSE都低于MLP。DM检验中，log MSE有七组达到5%显著性，唯一例外是10分钟Universal；QLIKE仅10/30/60分钟Augmented三组显著。因此可以写为LSTM在次日任务上具有一致方向优势，但QLIKE证据集中在市场增强方案，不能写成所有单元均显著。

同模型的日内输入与Daily2Daily比较显示：LSTM Universal在10/30/60分钟的log MSE改善均显著，Augmented在30/60分钟显著、10分钟仅方向改善。QLIKE方面，Universal在30/60分钟显著改善，Augmented仅60分钟显著，10分钟Augmented甚至轻微变差但不显著。这支持“日内信息能够改善次日预测”的条件性版本，并不支持所有频率和方案普遍改善。

按每个任务六个非线性候选计算的5% MCS中，日频保留LSTM Augmented和MLP Augmented；10/30分钟保留四个神经网络候选并排除两项XGBoost；60分钟保留LSTM Augmented及两项MLP。MCS会随线性候选加入而变化。完整汇总、两两DM、日内对日频DM和分任务MCS位于`artifacts/research_v3_author/reports_current/nextday_nonlinear/`。

Table 5每个频率15项已定义候选的完整共同样本排名、两两DM和MCS也已生成，位于`artifacts/research_v3_author/reports_current/intraday2daily_full/`。三项Augmented LASSO按预注册边界留空。由于若干线性候选存在巨大的高方差QLIKE尾部，完整MCS保留了许多平均损失明显较差的模型；MCS纳入不能解释为模型获胜，正文应同时报告均值、中位数和P90。

同一报告已按原文Eq. (21)、SR=0.4、γ=2计算无交易成本RU，并由独立脚本复算45项结果；完美预测的实现锚点为4%。10/30/60分钟最高RU均来自LSTM Augmented，分别为3.75328%、3.75682%和3.76038%，与三个频率的最低QLIKE模型一致。RU-TC因缺少bid/ask数据未构造。
