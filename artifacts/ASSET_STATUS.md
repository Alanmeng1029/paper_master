# 数据资产状态

更新：2026-09-13。当前正式研究主线是 `research_v3_author/` 的固定81股票基线。
`research_v2/` 仅保存可复用的参考资产与历史工程记录，不得作为新模型的正式输入。

| 路径 | 内容 | 状态与处理 |
|---|---|---|
| `research_v3_author/intervals/` | 2,101日的10／30／60分钟基础区间统计 | 保留，正式基础资产 |
| `research_v3_author/intervals_by_stock/` | 当前固定81生产所需的按股分区 | 保留，正式生产输入 |
| `research_v3_author/reference/fixed_universe/` | 固定81名单、100候选、剔除原因与清单 | 保留，固定池定义 |
| `research_v3_author/observations_fixed81_zero_flags/` | 10分钟70MiB、30分钟25MiB、60分钟13MiB；含完整时钟、零标记与包含自身市场序列 | 保留，当前模型和共同性输入 |
| `research_v3_author/experiments_fixed81_zero_filtered/` | 30分钟和60分钟OLS/HAR/LASSO正式非零样本预测；10分钟生产中 | 保留，可引用阶段结果 |
| `research_v3_author/experiments_fixed81_zero_filtered_mps/` | 30分钟和60分钟MLP两方案的权重、预测与验收；10分钟生产中 | 保留，可引用阶段结果 |
| `research_v3_author/reports_current/horizon=30/`、`horizon=60/` | 各10项共同样本、DM、MCS及报告 | 保留，当前阶段比较 |
| `research_v3_author/reports_current/commonality/` | 三频率共同性与描述图的SVG、PNG、CSV及manifest | 保留，可引用图表资产 |

## 隔离的历史资产

`experiments_fixed81/`、`experiments_fixed81_reviewed/`、`observations_fixed81/`与动态
`experiments/`均不属于当前正式比较。它们在生成可校验归档包前不删除；归档后从活动目录移除，
但保留路径、哈希、大小、恢复命令和适用协议的台账。

不要按名称中的 `v2` 直接删除代码或资产：V3区间层仍复用部分经过核验的低层函数。删除旧入口前，
须先抽出共享实现并完成数值一致性测试。
