# 下一60分钟行业扩展

本目录仅对应预测下一60分钟，区别于60分钟输入预测次日。

协议：[60分钟行业扩展计划](../../docs/planning/60分钟行业扩展计划_2026-10-05.md)。主线：10/30/60分钟已有基准→30分钟行业→60分钟行业跨期限检验；次日为扩展。10分钟不追加训练、无新增种子。

## 重建命令

```bash
PYTHONPATH=src .venv-research/bin/python scripts/freeze_industry_60m.py
PYTHONPATH=src MPLCONFIGDIR=/tmp/industry60-mpl .venv-research/bin/python scripts/run_industry_60m.py --phase pilot
PYTHONPATH=src MPLCONFIGDIR=/tmp/industry60-mpl .venv-research/bin/python scripts/run_industry_60m.py --phase full
PYTHONPATH=src OPENBLAS_NUM_THREADS=4 MPLCONFIGDIR=/tmp/industry60-mpl .venv-research/bin/python scripts/report_industry_existing_robustness.py --task 60m
PYTHONPATH=src OPENBLAS_NUM_THREADS=4 MPLCONFIGDIR=/tmp/industry60-mpl .venv-research/bin/python scripts/report_industry_cross_horizon.py
```

LSTM需要本机MPS，受限进程若无法访问则直接报错，不自动切CPU。队列串行，并以训练锁阻止本队列同时运行。完整矩阵45项，已有首窗可验证哈希后复用。预测、权重、冻结特征、日志在`artifacts/research_v3_author/industry_core_60m_frozen_v1`，各版本隔离。

`M1.json`记录首窗实测与全量估算；`queue.json`记录运行状态。全量结果与跨期限图仅在45项完整且审计通过后生成。科学验收不要求改善显著；不得依据首窗方向减少成员、删除窗口或调整资格。

## 当前状态：全量完成并通过审计

截至本次2026-10-13整理，工作流记录为`complete`：全量训练、60分钟独立复核与跨期限报告均已完成。全量验收记录为`passed`，包含9项输入方案、45份窗口产物；本次整理未重新训练。

- [全量结果与比较口径](全量结果/REPORT.md)。
- [30/60分钟行业增量对照](跨期限比较/REPORT.md)。
- [最终汇报结果快照](../../docs/paper_results/releases/2026-10-13/README.md)。

OLS的行业增量在两个期限的QLIKE和log-MSE方向一致；LSTM无一致行业收益。完整结果、日期块区间、多重检验和序列布局限制以报告为准。原始验收清单及工作流日志保留于实验版本目录，不能把不同期限的绝对损失当成同一目标比较。
