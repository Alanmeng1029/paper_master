# Rust v3 HAR 首轮正式验收

> 文档分类（2026-09-13）：**历史过程/已替代方案**，不作为当前正式实验入口或论文主结果。见[文档分类](../../INDEX.md)与[当前计划](../../planning/PRODUCTION_PLAN.md)。

配置：Liquid100、30 分钟、作者 HARD 特征、初始 1,000 交易日、固定起点扩展窗、
250 日更新。Rust 负责 observation 与特征；Python 仅以 `LinearRegression` 拟合。

| 方案 | 预测行 | 股票 | 窗口 | 预测日期 | 预测有限 | 平坦 MSE | 平坦 QLIKE |
|---|---:|---:|---:|---|---|---:|---:|
| Single | 880,404 | 380 | 5 | 2022-02-17 至 2026-08-28 | 是 | 2.317428 | 4.8411e6 |
| Universal | 880,700 | 381 | 5 | 同上 | 是 | 2.331117 | 6.1531e6 |
| Augmented | 880,700 | 381 | 5 | 同上 | 是 | 2.203734 | 4.3737e6 |

Universal 与 Augmented 的共同样本为 880,700 条，目标标签完全一致；两者均无重复
预测键。表中损失是工程健康检查的平坦行均值，**不是**最终论文报告的股票等权、
共同样本统计结论。

## 已验收链路

1. Rust 从 v3 `intervals_by_stock` 与 reference 生成 observation；
2. Rust 以作者 `ffill → 全样本 0.1%/99.9% 截尾 → log → shift(-1)` 逻辑生成
   HAR 特征；
3. Python 仅读取 `features_rust/`，按 `target_trade_date` 清除进入测试窗的训练标签；
4. 每个产物均有 Rust feature manifest 和训练 manifest。

## 后续限制

OLS/LASSO 的连续滞后为 160/320 列，直接物化将产生数十 GiB 临时数据。下一步
必须实现 Rust 按窗口/股票批流生成并由 Python 即时拟合的接口，不能直接扩展当前
HAR 批量 Parquet 方案。
