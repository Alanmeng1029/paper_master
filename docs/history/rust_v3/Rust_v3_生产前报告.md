# Rust v3 正式特征生产前报告

> 文档分类（2026-09-13）：**历史过程/已替代方案**，不作为当前正式实验入口或论文主结果。见[文档分类](../../INDEX.md)与[当前计划](../../planning/PRODUCTION_PLAN.md)。

状态：**待确认，尚未启动正式特征全量生产**。本报告的基准日期为 2026-09-12。

## 权威规格锁定

| 项目 | 锁定处理 | 权威依据 |
|---|---|---|
| 特征序列 | 20 个交易日的连续 bin：10/30/60 分钟分别 480/160/80；最旧到当前，按时间步交错个股/市场通道 | 作者 `hf_linear.py`、`hf_lasso.py`、`hf_dnn.py` |
| HAR | 当前个股 log RV、作者窗口、20 日 diurnal；Augmented 仅追加市场滚动和市场 diurnal，**不加当前市场项** | 作者 `hf_hard.py` |
| 市场 | 当前池内、等权、包含自身的 log RV 均值 | 作者 `mean_logvol` |
| 缺失与截尾 | 先逐列全样本 `ffill`，后逐列 0.1%/99.9% 截尾，后 `log(RV+1e-16)` | 作者四个公开脚本 |
| 标签 | 对完成上述前向填充的 log RV 直接 `shift(-1)`；可跨午休和交易日 | 作者 `preprocess.y = target.shift(-1)` |
| 收益 | 仅相邻、同一交易时段分钟收益；午休/隔夜不构造分钟收益 | A 股数据结构适配，已验收 |
| LASSO | RV+收益连续滞后；`alpha=1e-4`、`tol=1e-3`；没有作者 Augmented LASSO | 作者 `hf_lasso.py` |

论文与作者代码冲突时，以上采用用户已确认的“作者代码优先”；论文独有的
XGBoost/LSTM/SARIMA/SHAR/HARQ 不能混入本轮作者特征正式产物。

## 已有基线与候选状态

- 已验收 v3 输入：2,101 个交易日分区、82,709,568 行、1,197 股票；迁移前后
  RV 总和与相邻收益计数一致。
- 临时 Python prepared 基准：Liquid100 / 30 分钟 / HAR，1,197 股票，每股
  16,808 格，共 20,119,176 格；它只作诊断基准，不是正式资产。
- Rust 候选 observation：已从 `intervals_by_stock` 和 reference 直接重建同样
  的 1,197 × 16,808 时间格；候选目录约 0.783 GiB，并保留 `.stage`。
- Rust/Python 特征公式的小样本核验已通过：OLS Augmented 320 维、LASSO
  Universal 320 维零差异；HAR Augmented 13 维最大差异 `1.24e-14`。

## 必须修正后才能生产的发现

当前 Python prepared 试产和 Rust v3 feature parity producer 均错误要求下一标签
格 `is_observed=true`。这与作者代码不一致：作者先 `ffill`，再直接 `shift(-1)`。
正式 Rust 特征必须允许下一格为 ffill 后的有效值；origin 也不能以原始完整性
额外筛除。`is_observed` 仅作为来源质量审计字段保留。

因此，既有 Python HAR 预测和 Rust feature 小样本对照都只能作为工程诊断，不能
成为正式结果或正式 Rust/Python 通过证据。

## 本轮正式生产范围

在完成上述标签修正与重新核验后，只生产作者代码可覆盖的：

1. 10、30、60 分钟的 Rust observations；
2. OLS：Single / Universal / Augmented；
3. HAR：Single / Universal / Augmented；
4. LASSO：Single / Universal（明确不生产 Augmented）；
5. 每个组合的 Rust 特征 Parquet、manifest、输入/配置/代码指纹。

Python 只读取这些特征进行拟合、预测和评估。

## 资源、检查点与验收

- 两遍 observation：第一遍逐股 ffill/截尾并归约市场和；第二遍回填市场。
  性能代价是一次额外顺序 I/O，收益是内存严格受限于单股时间格和约 50k 市场格。
- 预计空间：每个 30 分钟 pool/model observation 约 0.4 GiB 最终层；特征矩阵
  随 320–960 列大幅增长，按组合单独分区、完成后立即训练并仅保留最新版本。
- 先跑 Liquid100/30 分钟的 Rust 修正后验证；验收包括键数、标签、特征、市场、
  ffill 标记、全样本分位边界和 manifest。
- 通过后才扩展到其余 horizon/pool/model；任一验收失败，停止扩展并保留候选
  及差异报告，不覆盖已验收资产。

## 回滚点

- Git：`c138bcb` 是 Rust 特征展开器的初始 parity 提交；当前 observation producer
  尚未提交。
- Python prepared、旧 HAR 试产和 Rust candidate 均未被删除；在正式 Rust 特征
  验收前不作清理。
