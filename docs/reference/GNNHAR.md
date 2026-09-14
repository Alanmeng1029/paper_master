# GNNHAR 论文详解：图神经网络与已实现波动率溢出

- **论文**：Zhang, Pu, Cucuringu & Dong (2025), "Forecasting Realized Volatility with Spillover Effects: Perspectives from Graph Neural Networks", *International Journal of Forecasting* 41(2)（[ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0169207024000967)｜[arXiv:2308.01419](https://arxiv.org/abs/2308.01419)）
- **代码**：已 clone 至 [GNNHAR/](../../GNNHAR)（官方仓库 `chaozhang-ox/GNNHAR`，MIT 协议，9 个 Python 文件）
- **作者谱系**：第一作者 Chao Zhang 与 Cucuringu 即模板论文《Volatility Forecasting with Machine Learning and Intraday Commonality》(JFEC 2024) 的作者——**同一研究程序的续篇**：模板论文把跨股票信息压缩成一个"市场平均"，GNNHAR 把它展开成一张股票间的网络。
- **一句话**：在 HAR 的自回归骨架上加一个"邻居波动率"项，且用图神经网络把这个邻居项做成非线性的；邻居关系由 Graphical LASSO 从收益的条件依赖结构中估计，每次重训时更新。

---

## 1. 核心思想：从"共同性"到"溢出网络"

模板论文的 Augmented 方案用 `RV_M = (1/N)Σ RV_i`（全市场等权平均）捕捉共同性——隐含假设所有股票对称暴露于同一个共同因子。GNNHAR 的立场是：**共同性是有结构的**——每只股票的邻居不同（IBM 连着 JPM/GS，而不连麦当劳）、溢出强度不同、还存在多跳传导（A 的波动影响 B，B 再影响 C）。这套语言来自网络经济学与"波动率溢出"文献，而实现工具是图神经网络（GNN）：**每只股票 = 节点，条件依赖 = 边，节点的输入特征 = 该股票自己的 HAR 三项滞后**。

## 2. 模型：HAR → GHAR → GNNHAR 三级递进

### 2.1 三级公式

设 `V_{:,t-1} = [RV_{t-1}, RV^{(5)}_{t-1}, RV^{(22)}_{t-1}] ∈ R^{N×3}` 为全市场节点特征（日/周/月三项 HAR 滞后），`A` 为邻接矩阵，`W = D^{-1/2} A D^{-1/2}` 为对称归一化。

| 模型 | 公式 | 含义 |
|---|---|---|
| **HAR** | `RV_t = α + V β + u` | 只看自己（0 跳），OLS |
| **GHAR**（作者 2022，线性图版） | `RV_t = α + V β + W·V·γ + u` | 加一项"邻居 HAR 特征的加权线性聚合"；A=I 时退化为 HAR |
| **GNNHAR**（本文） | `RV_t = α + V β + GNN(V, A)·γ + u` | 邻居项换成非线性 GNN |

**关键设计：自身 HAR 分支保持线性，GNN 只负责溢出通道的非线性**。两个分支解耦，使得"非线性溢出"的边际贡献可以被干净识别（对照实验 FVU 分析正是利用这一点）。

### 2.2 GNN 层细节（代码级，`GNNHAR.py:128-145`）

- 层变换：`H^{(l+1)} = ReLU( Â · H^{(l)} Θ^{(l)} )`，`Â` 已预先归一化，层内只做 `node_feat @ weight` 再左乘邻接矩阵——**修改版 GCN，无自环**（自环信息由线性 HAR 分支负责）。
- 版本：`GNNHAR1L/2L/3L` 分别叠 1/2/3 个 `GraphConvLayer(3→n_hid)`，末端 `Linear(n_hid→1)`；隐藏维默认 9（网格搜索 {3,6,9,16,32} 选出，附录图 B.1）。
- 所有模型最后过 `ReLU` **保证方差预测非负**（GHAR.py 的线性版则把负预测替换为该股票训练期最小值，`GHAR.py:203-210`）。
- 层数 = 感受野 = 跳数：DJIA 图直径 3（附录表 A.2 的最短路分布：SPD1 占 57.7%、SPD2 占 41.8%、SPD3 占 0.5%），故最深 3 层；S&P100 直径 5（24.3/61.2/12.0/2.2/0.3），最深 5 层。

### 2.3 图怎么建（`GHAR.py:134-145`，GNNHAR.py 同款 `Compute_Adj`）

1. 每个重训日，取窗口内（最多 1000 天）的**日度收益**（不是波动率）；
2. `sklearn.covariance.GraphicalLassoCV` 拟合精度矩阵，α 由 CV 自动选择（日志会打印选中 α 与稀疏度）；
3. `A[i,j] = 1 ⟺ 精度矩阵 Θ[i,j] ≠ 0`（**条件依赖**：控制所有其他股票后仍相关——剔除了"同受市场驱动"的伪相关），去自环；
4. 对称归一化 `D^{-1/2} A D^{-1/2}`（行和平方根逆，ε=1e-8）。

选择 GLASSO 的理由：高维稳健（N 可以接近 T）、直接给条件独立结构、CV 定稀疏度。**不是**相关系数网络、不是 lead-lag 网络。图随每个滚动窗口重估（准动态，无全样本前视）。

### 2.4 损失函数：MSE 与 QLIKE 都可作训练损失

`Loss` 类（`GNNHAR.py:316`）：QLIKE 训练实现为 `mean( RV/(RV̂+1e-4) − log(RV/(RV̂+1e-4)) )`，分母加 **1e-4 稳定项**。论文强调 **估计准则（EC）与预测损失（FL）的区分**：MSE 训练和 QLIKE 训练的模型都在两种 FL 下评估。QLIKE 对低估惩罚更重（图 4），这是动荡期优势的来源。线性 HAR/GHAR 的 QLIKE 版本无闭式解，用 Adam 优化。

## 3. 数据与处理全流程（`data_subsample.py` → `compute_vol.py`）

| 步骤 | 实现 | 细节 |
|---|---|---|
| ① 原始数据 | LOBSTER 分钟级（付费），逐股票逐日 CSV | 最优买卖价 |
| ② 价格 | mid-price = `(ask_1+bid_1)/2`，1 分钟对数收益 | 与模板论文同口径 |
| ③ 完整性检查 | 仅保留恰好 **391 行**的交易日（9:30–16:00 共 390 分钟+1 锚点）；剔除 07-03、12-24 半日；买卖价差 >50% 的日期打印人工核查 | `data_sanity` |
| ④ 合并面板 | 全股票 outer join 成 (T×N) 面板 | `merge_data` |
| ⑤ 5 分钟采样 | **把 5 根 1 分钟收益求和**得到 5 分钟对数收益（一致聚合），时间戳取第 5 分钟 | `data_subsample` |
| ⑥ winsorize | 收益 ×100 后按列 **0.5%/99.5% 分位截尾**（注意：这与模板论文文本一致，而模板论文官方代码是 0.1/99.9——GNNHAR 代码回到了论文口径） | `compute_vol.py:43-52` |
| ⑦ 日度 RV | 日内 5 分钟收益平方求和（`min_count=1`）；日收益 = 5 分钟收益求和 | `compute_variance` |
| ⑧ 多期限目标 | 周度/月度 = 未来 h 日 RV 求和（`shift(-i)` 累加） | `Compute_Horizon` |
| ⑨ 缺失处理 | 特征/目标/收益全部 `fillna(ffill)`（与模板论文官方代码同款做法——移植到 A 股时建议换成日历精确滞后） | `GHAR.py:41` 等 |

**样本**：DJIA 全期连续交易的 27 只成分股（沿 Bollerslev et al. 2016 的连续交易过滤），2007-07-01–2021-06-30；稳健性宇宙 S&P100。RV 水平值建模（**不取对数**——与模板论文的 log-RV 口径不同，这点移植时要注意）。

## 4. 完整实验流程（walk-forward）

```
对 2011-07-01 起的每个重训日（每 22 个交易日 = 月度步进）:
  ├─ 窗口 = 过去 1000 个交易日
  │    ├─ 用窗口内日度收益重估 GLASSO 图（α 由 CV 选）
  │    ├─ 训练段 = 窗口前 36 个月，验证段 = 最近 12 个月
  │    │    （稳健性：47 月训练 + 1 月验证，表 4）
  │    ├─ GNNHAR: Adam(lr 1e-3, weight_decay 1e-5), 最多 5000 epochs,
  │    │    验证损失选最优 checkpoint；验证损失 >100 或连续改善 <1e-6
  │    │    时换种子重启（"Restart Training" 启发式）
  │    ├─ 集成: numNN 个随机初始化，Screen_Ensemble 只保留验证损失
  │    │    ≤ 50 分位的成员再平均（无前视）
  │    └─ HAR/GHAR(MSE): OLS 拟合于 训练+验证；QLIKE 版用 Adam
  └─ 测试 = 未来 22 个交易日（完全样本外），滚动至 2021-06-30
     → 共 10 年 OOS（2011-07 ~ 2021-06）
```

预测期限：1 天 / 1 周（h=4）/ 1 月（h=21），目标为累积 RV。评估：MSE、QLIKE、逐股与截面的 Diebold–Mariano 检验、Model Confidence Set（`MCS.py` 为 Hansen–Lunde–Nason 2011 Econometrica 的实现）——与模板论文同一套评估协议。

## 5. 图表清单与各自结论

**图（8 主 + 3 附录）**

| 图 | 内容 | 结论 |
|---|---|---|
| Fig 1 | 多跳溢出示意（IBM←JPM/GS 一跳，←AXP/CVX/BA 二跳） | 概念图（非实际估计） |
| Fig 2 | 5 节点示例图 + 邻接矩阵 + 二跳邻接 | 定义 Q¹/Q² 邻居集 |
| Fig 3 | GNNHAR 架构示意 | 双分支结构 |
| Fig 4 | MSE vs QLIKE 损失曲线（RV=1） | QLIKE 对低估惩罚不对称 |
| Fig 5 | 分组箱线图：全期/平静日(后90%)/动荡日(前10% RV) 的误差与比率 | QLIKE 训练在动荡期优势明显 |
| Fig 6 | HAR 的 β_d 系数轨迹（MSE vs QLIKE 估计）叠加 S&P500 ETF RV | QLIKE 估计在 2015-12–2016-02、2020-03/04 危机中适应更快 |
| Fig 7 | GNNHAR2L vs 1L 的 DM 检验 | 二跳增益不显著（截面 p≈75%） |
| Fig 8 | 节点嵌入的 log MAD 随层数 | 3 层过平滑的证据 |
| B.1 | 隐藏维 {3,6,9,16,32} 验证曲线 | 9 最优 |
| C.1 | GHAR2Hop vs GHAR 的 DM | 二跳线性也无增益（p≈35%） |
| C.2 | 各跳系数均值（0/1/2 跳 × 期限） | 日度系数随跳数衰减，二跳≈一跳的 1/8；周/月跳系数为负（共线性） |

**表（5 主 + 2 附录）**

| 表 | 内容 | 关键数字 |
|---|---|---|
| Tab 1 | OOS 损失比（基准 HAR_M=1.000），1天/1周/1月 × MSE/QLIKE | **最优日度模型 GNNHAR1L_Q：MSE 比 0.867（↓13%）、QLIKE 比 0.961**；线性 GHAR_M 只到 0.927——非线性溢价明显；周度 QLIKE 0.913；**月度增益消失（≥1）** |
| Tab 2 | 分市场状态（后90% vs 前10% RV 日） | 动荡期赢家：GHAR_Q（QLIKE 口径）、GNNHAR1L_Q/2L_Q（MSE 口径） |
| Tab 3 | FVU（相对 HAR_M 的"未被解释预测方差"份额） | 动荡日 FVU 更高（如 GNNHAR2L_Q 一月动荡日 1.391）——**非线性溢出主要是动荡期现象**；GNNHAR1L 的 FVU 缺口（vs 结构相同的 GHAR）= 非线性的净贡献 |
| Tab 4 | 47月训练/1月验证 | 结论不变 |
| Tab 5 | S&P100 宇宙（最深 GNNHAR5L_Q） | GHAR、GNNHAR1L 仍胜 HAR；更深仍退化 |
| A.1 | 各股日度 RV 描述统计 + 指数归属 | 27 只 DJIA 名单 |
| A.2 | 最短路（SPD）频率分布 | DJIA 直径 3 / S&P100 直径 5 → 决定最大层数 |

## 6. 五个核心结论

1. **非线性溢出有一跳价值的全部**：日度 MSE 降 13%（相对 MSE 训练的 HAR），且 QLIKE 口径也显著（进 MCS）。
2. **多跳无增益**：二跳 DM p≈75%；三跳因过平滑退化（嵌入 MAD 诊断）——"图"的价值在一跳邻域的非线性聚合，不在更深的传播。
3. **期限单调衰减**：日 > 周 > 月；月度上 HAR 的长记忆自身项已足够。
4. **QLIKE 作训练损失是一致性增益**，动荡期尤甚（对低估的重惩罚 + 系数适应更快，图 6）。
5. **非线性的价值集中于动荡期**（FVU 分层证据）——与 Bucci (2023) "NN 优势在高不确定期"相互印证。

## 7. 代码仓库指南

**文件地图与运行顺序**（README 规定）：

```
data_subsample.py → compute_vol.py → GHAR.py（线性基准）→ GNNHAR.py（主模型）
                                        ↓ 预测结果 CSV
              Summary_Results.py（MSE/QLIKE/MCS）、Summary_Regime.py（分状态）、BoxPlot_Error.py
```

`GNNHAR.py` 关键命令行参数：`--window 22`（月度步进）、`--valid_len 22`、`--model_name GNNHAR1L`、`--adj_name glasso`、`--loss MSE|QLike`、`--n_hid 9`、`--batch_size 128`、`--lr 1e-3`、`--numNN`（集成数）、`--universe DJIA|SP100`、`--horizon 1`。`GHAR.py` 默认 `--adj_name iden+glasso`（自身特征与邻居特征拼在一起进一个池化 OLS）。

**环境**：Python 3.8.18、PyTorch 2.0.1、sklearn 1.3.0；作者硬件 A100 40GB + EPYC 7713 + 1TB 内存（27 只股票的图不大，普通工作站可跑）。

**直接运行会遇到的坑（研究代码，非开箱即用）**：
1. 所有脚本头部 `path = 'your_local_path'` 需替换；
2. `compute_vol.py:106` 宇宙循环用 `'DJIA30'`，但字典键是 `'DJIA'`（`data_name_dic`）——按原样跑会 KeyError；
3. `compute_vol.py:105` 的 `horizon = 5` 是演示值，论文实际需要 h=1/4/21 三套目标文件；
4. LOBSTER 数据需自行购买；
5. 论文正文与代码的已知小出入：论文写 batch 32，代码默认 128；HAR 周月项代码实现为"滞后 1..5 / 1..22 的等权均值"（`GHAR.py:76-80`），与正文表述的窗口划分略有差异——**复刻时以代码为准并自行声明口径**。

## 8. 与模板论文（你的项目底稿）的对照

| 维度 | 模板论文 (JFEC 2024) | GNNHAR (IJF 2025) |
|---|---|---|
| 跨股票信息 | 市场平均 RV（Augmented，一个标量特征序列） | GLASSO 条件依赖图上的邻居聚合 |
| 建模对象 | **日内** RV（10/30/65 分钟），log-RV | **日度/周/月** RV，水平值（不取 log） |
| 模型集合 | SARIMA/HAR-D/OLS/LASSO/XGBoost/MLP/LSTM | HAR/GHAR/GNNHAR×{MSE,QLIKE}×{1,2,3,5 层} |
| 数据处理 | 0.5/99.5 winsorize（文本）；官方码 0.1/99.9 | 代码即 0.5/99.5；mid-price 1min→5min 求和 |
| 滚动协议 | 扩展训练窗+1 年验证，**年度**更新 | 固定 1000 天窗（36+12 月），**月度**更新 |
| 评估 | MSE/QLIKE + DM + MCS + RU/RU-TC | MSE/QLIKE + DM + MCS（无经济效用） |
| 对非线性的定位 | NN 整体优于线性（MLP/LSTM） | 非线性只放在溢出通道；自回归项保持线性 |
| 共同结论 | 跨股票信息 + 非线性 = 增益 | 同；且增益集中在动荡期、短期限 |

**谱系**：Single（只看自己）→ Universal（池化共享参数）→ Augmented（加市场平均）→ GHAR（邻居线性）→ GNNHAR（邻居非线性）。你的 `market_loo_current` 处于"全市场等权 LOO 平均"这一级；GNNHAR 是它的图结构精细化。

## 9. 对本项目的启示

1. **缺口确认**：模板论文做"日内 + 市场平均共同性"，GNNHAR 做"日度 + 图结构溢出"——**"日内 + 图结构"至今无人做**（文献综述 G8 的具体化）。你的 A 股项目完成后，用日内 RV 建 GLASSO 图（或利用 AM/PM 双时段做分时段图）做日内 GNNHAR，是方向明确的下一篇。
2. **设计警示可直接引用**：一跳即全部增益（别堆层）；图必须随窗口重估（他们月度重估，呼应你对前视偏差的审计立场）；QLIKE 可作训练损失（含 1e-4 稳定项的实现细节）。
3. **可检验推论**（预注册进结果章）：A 股同步性高（Morck et al. 2000）→ GLASSO 图应更稠密 → 市场平均（你的 Augmented）可能已吸收大部分共同性 → 图结构的边际增益可能小于美股。无论结果方向如何都有解释框架。
4. **移植注意**：GNNHAR 建模 RV 水平值（非 log）、ffill 补缺、全样本分位 winsorize——移植到你的框架时需换成 log-RV、日历精确滞后、拟合期 winsorize，与《论文实现对照审计.md》的协议保持一致。
