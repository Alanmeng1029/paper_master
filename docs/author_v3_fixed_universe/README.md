# 作者对齐的 A 股固定池复现规范

状态：**基线规范已冻结，尚未生产固定池 observation 或正式预测**。本目录是
`research_v3_author` 后续复现的当前权威说明；旧的动态 Liquid100 试产仅作诊断，
不可作为最终基线结论。

## 1. 目标与权威顺序

本基线复现论文的结构，而不是声称在 A 股数据上复原作者的美股数值。权威顺序为：

1. 作者公开代码 `IntradayVoltility/`，上游提交
   `826e915a188f0f855dc756ef072dd685c79b3eba`；
2. 论文《Volatility Forecasting Markdown.md》；
3. 明确标注的 A 股适配决定。

论文先取 S&P 500 最流动的 100 只股票，随后剔除不能覆盖全样本的股票，最终留下
93 只。作者四个核心脚本均使用 `data.columns[:93]`。因此，A 股基线的正确标签是
`a_share_fixedN`：先一次性选择 100 个候选，再经过完整样本覆盖检查后固定为 N 只。
若 N 恰为 97，可以称为 `a_share_fixed97`，但不能称为作者原始股票池。

## 2. 固定池形成规则

### 2.1 一次性候选选择

- 选择日：数据起点后第一个拥有完整前 60 个已观察交易日的交易日；该 60 日窗口不
  进入建模样本。
- 候选范围：该选择日前 60 个交易日内成交额历史完整的 A 股证券。
- 排序指标：前 60 个交易日的**日成交额均值**，使用选择日之前的数据；与当前
  `select_liquid100` 的 `shift(1).rolling_mean(60)` 定义一致。
- 取排名前 100；相同成交额按 `ts_code` 升序打破平局。
- 名单形成后永久固定，所有后续日期均不得重选、替换或增补。

### 2.2 覆盖筛选

按论文的全样本可得性筛选 100 个候选。证券需在基线研究期的首尾均有原始区间可用；
内部偶发缺失仍按作者 `ffill` 处理。未通过者被剔除，**不补足到 100**。该筛选使用
全样本信息，带有与论文相同的生存者偏差，必须在运行 manifest 和报告中注明。

固定 N 名单、100 个候选、被剔除证券及逐项原因都必须写入
`artifacts/research_v3_author/reference/fixed_universe/`。后续模型只允许读取固定 N。

## 3. 统一数据层与模型特征层

“统一”指同一份时间、样本、预处理和标签契约，不指所有模型有同一张设计矩阵。

```text
minute intervals / returns
        ↓
固定 N 的 canonical observation（个股） + market observation（每时点一条）
        ↓  Rust feature contract
OLS / LASSO / HAR / MLP 的模型专属 X, y 批次
        ↓
Python 仅拟合、预测、评估
```

长期保存 canonical observation 和 market observation；不保存所有模型、频率、方案的
全量宽特征矩阵。Rust 对输入和输出附加 schema hash、配置 hash、股票名单 hash 与
代码 commit；Python 拒绝混用不一致的批次。

### 3.1 30 分钟特征契约

一个交易日有 8 个 30 分钟区间，连续 20 个交易日的序列长度为 160：

| 模型 | 作者对齐输入 |
|---|---|
| OLS / MLP Universal | 个股连续 160 个 log RV 滞后 |
| OLS / MLP Augmented | 个股 160 + 固定池市场 160，共 320 列 |
| LASSO | 个股 RV 160 + 个股收益 160，共 320 列；无作者 Augmented LASSO |
| HAR | 当前 log RV、作者窗口滚动均值、日内项；Augmented 再加市场滚动项 |

10 分钟和 60 分钟分别使用 480、80 个连续滞后；日频为 20 个交易日。分钟收益不跨
午休或隔夜连接；预测标签按作者 `shift(-1)` 取下一个连续区间，可跨边界。

### 3.2 预处理与标签

对作者核心日内模型，顺序固定为：先前向填充、逐证券全样本 0.1% / 99.9% 截尾、
`log(RV + 1e-16)`，随后 `target.shift(-1)`。这是作者代码口径，含全样本截尾的
前视影响；不能表述为因果预处理。日频的截尾差异按各作者脚本另行记录。

## 4. Rust 到 Python 的生产接口

Rust 是唯一的正式特征计算器，Python 不得重新计算滞后、市场序列、目标或样本筛选。

| 模型 | Rust 输出 | Python 工作区 |
|---|---|---|
| OLS | 按股票、窗口的 `X, y, key` Arrow/Parquet 批次 | 流式累加 `X'X`、`X'y`，按作者 `inv(X'X)X'y` 拟合；预测后删除批次 |
| LASSO | 同上 | 流式累加中心化 Gram 与 `X'y`，使用与 sklearn Lasso 同目标的坐标下降；小样本须对照 sklearn |
| HAR | 低维 `X, y, key` 批次 | OLS 方式拟合 |
| MLP | 同上 | 当前一个训练窗保留可重复读取的临时缓存，以支持多 epoch；窗口结束删除 |
| XGBoost | 与 OLS/MLP 相同的连续滞后特征批次 | 当前训练/验证窗建立临时 DMatrix/外存缓存，按论文早停后删除 |

分块必须按作者更新窗而非自然年：OLS/HAR/MLP 初始 1,000 日、固定起点扩展并每
250 日更新；LASSO 滚动 800 日并每 60 日更新。跨年块自动携带不少于 20 个交易日的
历史，不允许以自然年边界截断滞后。

## 5. 论文补充模型：XGBoost

XGBoost 出现在论文主结果和附录 B.1，但作者公开仓库没有对应脚本。因此它复用本规范
的固定池、observation、Rust 特征和键/标签契约，却必须在每一份产物中标记为
`paper_appendix_B_supplement`，不能表述为“作者代码逐行复现”。

- 输入：与 OLS/MLP 相同的连续个股 RV 滞后；Augmented 再加入市场滞后。Single、
  Universal、Augmented 均可定义。
- 训练：Python XGBoost；学习率 `0.1`、最大深度 `10`、最多 `2,000` 棵树、验证集
  early stopping `10` 轮，均来自论文表 B.1。
- 缓存：树模型需要反复访问训练样本，不能像 OLS/LASSO 一样只保留 Gram 矩阵。Rust
  为当前训练/验证窗生成临时特征块，Python 建立 DMatrix（必要时外存）后训练；窗结束
  删除。不得建立全样本、全频率的 XGBoost 宽特征仓库。
- 验收：先用固定池 30 分钟首窗测量内存、耗时、最佳树数、early-stop 轮次和预测键；
  在该基线通过前不启动完整 XGBoost 矩阵。

## 6. 生产顺序与验收

1. 生成并审计固定 100 候选和固定 N 名单；
2. 从已验收的分钟 RV 基础层重建固定池 observation 与独立市场序列；
3. Rust/Python 特征 Oracle 做单股、跨日、午休、隔夜和股票边界数值核验；
4. 固定 N / 30 分钟 HAR 首窗；
5. 记录资源基线后运行 OLS、LASSO、HAR；
6. 再运行明确标记的论文补充 XGBoost，以及 MLP/LSTM 等神经网络；
7. 最后才运行动态 PIT Liquid100 等 A 股扩展。

全量或大范围生产前必须先写生产前报告和受限基线。正式交付只保留基础数据、
canonical observation、市场序列、名单、预测、模型/运行 manifest、报告和代码；
临时宽特征可从上述资产重建。
