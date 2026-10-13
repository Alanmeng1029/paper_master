# A 股日内波动率共同性研究

本目录是论文的独立衍生数据与实验项目，只读取 Quant_Alpha 的分钟 Parquet，绝不修改其数据湖。

Obsidian 知识库：[阅读首页](00_知识库首页.md)（打开本项目目录作为仓库）。

**当前最终开题汇报（2026-10-13，35页）：[PDF](output/final/开题汇报.pdf) · [编辑与构建说明](output/开题报告/README.md) · [目录职责](output/README.md)。**

文档总入口：[docs/INDEX.md](docs/INDEX.md) · [当前论文结果包](docs/paper_results/current/README.md) · [当前生产计划](docs/planning/PRODUCTION_PLAN.md)。

完整学位论文正文与复现说明：[论文初稿](output/论文初稿/README.md)。行业核心与次日结果的新增检验：[现有预测稳健性复核](output/行业核心实验/现有预测稳健性复核/REPORT.md)。

当前正式主线是“作者代码对齐的固定81股票基线”。先读[当前论文状态](docs/paper_results/current/STATUS.md)和
[固定池复现规范](docs/author_v3_fixed_universe/README.md)。当前可引用的30分钟阶段结果在
`artifacts/research_v3_author/reports_current/horizon=30/`；共同性图表和CSV在
`artifacts/research_v3_author/reports_current/commonality/`。根目录旧V1命令仅保留工程历史，不能作为正式入口。

使用现有 `ml311` 环境：

```bash
PYTHONPATH=src /Users/alanmxy/anaconda3/envs/ml311/bin/python -m intraday_volatility --help
PYTHONPATH=src /Users/alanmxy/anaconda3/envs/ml311/bin/python -m intraday_volatility reference
PYTHONPATH=src /Users/alanmxy/anaconda3/envs/ml311/bin/python -m intraday_volatility rv --start 2026-08-28 --end 2026-08-28
```

产物写入 `artifacts/`；历史技术方案见 [docs/history/legacy/技术栈与数据落地方案.md](docs/history/legacy/技术栈与数据落地方案.md)。

Rust 对照实现位于 `rust/`，只用于检验 Python/Polars 的RV生产性能和数值一致性：

```bash
cd rust && cargo build --release --offline
target/release/intraday-vol-rust \
  --source-root /Users/alanmxy/Documents/Quant_Alpha/A_stock_database/lake \
  --reference-root ../artifacts/reference_v1 \
  --output-root ../artifacts/rust_benchmark/2022-01-04 \
  --trade-date 2022-01-04
cd ..
PYTHONPATH=src /Users/alanmxy/anaconda3/envs/ml311/bin/python scripts/compare_rust_parity.py \
  --python-base artifacts/rv_base_5m_v1/year=2022/trade_date=2022-01-04/base.parquet \
  --python-panel artifacts/rv_panel_v1/year=2022/trade_date=2022-01-04/panel.parquet \
  --rust-root artifacts/rust_benchmark/2022-01-04
```

将已验证的全量 Rust 面板接入特征和模型：

```bash
PYTHONPATH=src /Users/alanmxy/anaconda3/envs/ml311/bin/python -m intraday_volatility features \
  --panel-root artifacts/rust_full_v1 --output-root artifacts/features_rust_full_v1
PYTHONPATH=src /Users/alanmxy/anaconda3/envs/ml311/bin/python -m intraday_volatility train-har \
  --feature-source artifacts/features_rust_full_v1/features.parquet \
  --train-end 2020-12-31 --test-start 2021-01-01 --test-end 2021-12-31
```
