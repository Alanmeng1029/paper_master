# Rust v3 OLS 流式生产基线

测量时间：2026-09-12。该基线在启动任何全量 OLS 批次前完成；使用 release
二进制 `rust/target/release/intraday-vol-features-v3-rust`、正式
`observations_rust`、Liquid100 / 30 分钟、OLS Augmented。

## 已锁定的实现

1. Rust 对每只股票从正式 observation 层生成作者 `hf_linear.py` 的 20 个连续
   交易日滞后特征。Augmented 是自有 log RV 的 160 列加包含自身的市场 log RV
   160 列，共 320 列；市场没有额外的当期项。
2. Python 不生成特征，只在一个股票批次的 Rust Parquet 上累加 `X'X` 与 `X'y`，
   然后立即删除该临时批次；估计器严格采用作者代码的
   `inv(X'X) X'y`，矩阵奇异会失败，不能静默替换为伪逆。
3. 训练集从固定起点扩展：首窗为 1,000 个交易日，之后每 250 日更新；训练目标
   的 `target_trade_date` 严格早于 OOS 首日。OOS 仅在当期为 Liquid100 成员的行
   输出，但曾入池股票的入池前历史仍进入训练。
4. 两遍生成是有意的磁盘边界设计：第一遍累加训练正规方程，第二遍对 OOS 行预测。
   临时宽特征不被保留；它不会改变特征或估计口径，只增加顺序 I/O。

## 数值验收

| 检查 | 结果 |
|---|---:|
| 单股独立 Python Oracle 与 Rust OLS Augmented 特征 | 16,032 行，320 特征列，最大绝对差 **0** |
| 受限流式估计与一次性拼接作者正规方程 | 5,624 个相同 OOS 键，最大预测差 `4.73e-11` |
| 受限预测的有限 target / prediction | 5,624 / 5,624 |
| 重复 OOS 键 | 0 |

第二项的微小差异来自 BLAS 对分块 `X'X` 的浮点累加顺序；特征、标签、股票集合、
公式及固定起点窗口均相同。该误差远低于特征对照容差，保留为可审计的数值差异，
不宣称位级相同。

## 受限资源基线

| 项目 | 值 |
|---|---:|
| 曾为 Liquid100 成员、实际生成特征的股票 | 10 |
| 首个训练窗 / OOS 窗 | 1,000 日 / 250 日 |
| 该 OOS 窗实际仍为成员的股票 | 4 |
| 输出预测 | 5,624 行 |
| 墙钟耗时 | 5.15 s |
| Python 进程峰值 RSS | 816,988,160 bytes（约 0.761 GiB） |
| 临时宽特征保留 | 0 个 |

此前单股 Rust 直接物化基线为 OLS Augmented 约 0.21 s、45 MiB。因此完整
Liquid100 / 30 分钟 / Augmented（1,197 个 observation 股票、5 个更新窗、每窗
训练和预测各一遍）约需 11,970 次短 Rust 调用。按本基线线性外推，顺序运行约
**50--70 分钟**；实际耗时须以完整 manifest 记录为准。Python 进程和单个 Rust
worker 的峰值均低于 8 GiB 预算，但全量任务仍必须串行，以避免多份 320 列临时
矩阵同时驻留。

## 全量启动边界

本轮基线只覆盖 **Liquid100 / 30 分钟 / OLS Augmented**，没有产生正式预测。
启动全量前应明确记录：输入 observation manifest、release 二进制、代码 commit、
窗口清单、参数配置和上述数值验收。完成后仅保留正式预测与 manifest；宽特征临时
文件会删除，可从 observation 层和 Rust 代码重建。
