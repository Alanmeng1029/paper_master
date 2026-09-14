# Rust v3 全量特征资源基线

> 文档分类（2026-09-13）：**历史过程/已替代方案**，不作为当前正式实验入口或论文主结果。见[文档分类](../../INDEX.md)与[当前计划](../../planning/PRODUCTION_PLAN.md)。

测量时间：2026-09-12。输入是已完成的 Rust observation 候选层中
`000001.SZ` 的 Liquid100 / 30 分钟样本；该股票有 16,032 个有效样本。
运行的是 release 二进制，单进程。

| 特征组 | 维度 | 单股实际耗时 | 峰值内存 | 单股 Parquet | 1,197 股票线性估计 |
|---|---:|---:|---:|---:|---:|
| OLS Augmented | 320 | 0.21 s | 0.361 GiB | 45 MiB | 约 52.6 GiB |
| HAR Augmented | 13 | 0.02 s | 0.030 GiB | 2 MiB | 约 2.3 GiB |

这些是**宽特征直接逐股落盘**的保守体积估计；不同股票的有效行数不同，实际
值会改变。OLS Single/Universal 是 160 维，预期约为 OLS Augmented 的一半；
LASSO 为 320 维，与 OLS Augmented 同量级。

## 生产决策

不应一次性为所有 pool × horizon × model 写出完整宽特征矩阵：仅 30 分钟
Liquid100 的 OLS Augmented 就约 52.6 GiB，扩展到完整矩阵会制造数百 GiB
中间资产，违背“只保留最新版本”的目标。

正式采用以下受控策略：

1. Rust 先生成并验收一个 pool/horizon 的 observation 层；
2. 对一个模型/方案组逐股生成 Rust 特征；
3. Python 紧接着训练、写入版本化预测与完成记录；
4. 只有预测、manifest、数值核验通过，才删除该组宽特征；保留 observation
   和最终预测，随时可以从 Rust 再生特征；
5. 四线程仅用于相互独立的股票文件，单个 worker 保持约 0.36 GiB 的 OLS
   峰值，理论并行特征内存约 1.5 GiB，低于 8 GiB 预算。

## 本轮允许启动的生产批次

先运行 Liquid100 / 30 分钟的 HAR（Single、Universal、Augmented）作为正式
Rust 特征试产，因为其最小、可直接验证作者 HARD 特征；其 observation 已有
完整候选和全键 Rust/Python 对照。OLS/LASSO 的 160/320 维资产在 HAR 验收报告
出来后再单独启动，避免将 50 GiB 级中间层未经模型验收直接写盘。
