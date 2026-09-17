# 当前论文图表与图片索引

更新：2026-09-17。PNG用于预览，SVG用于论文排版，CSV用于复算。正文优先使用[详细论文式图册](../../../artifacts/research_v3_author/paper_results_detailed/REPORT.md)中的统一重绘版本；下表旧路径继续保留用于底层审计与历史追溯。

详细图册已经覆盖Figure 1–12与Table 1–6：日历图使用真实年月轴，日内图使用真实A股时段；Figure 1已修正为原论文定义的“return vs RV”，Figure 7/8统一为原论文的负值改善符号，Figure 6/11补齐方法示意图，Figure 12合并OLS系数与LSTM重训消融。Table 1–6全文统一内嵌在同一个`REPORT.md`中，不再拆分Markdown；图像和CSV分别用于排版与复算。

## 结果汇总图

| 内容 | PNG | SVG | 数据 | 状态 |
|---|---|---|---|---|
| 10/30/60分钟冻结候选Top 6 QLIKE | [PNG](../../../artifacts/research_v3_author/reports_current/results_summary/next_block_top6.png) | [SVG](../../../artifacts/research_v3_author/reports_current/results_summary/next_block_top6.svg) | [CSV](../../../artifacts/research_v3_author/reports_current/results_summary/next_block_top6.csv) | 当前结果汇总；10分钟XGBoost按研究决定未测试 |

## 正文采用图表

| 原论文对应项 | 当前文件 | 底层数据 | 状态 |
|---|---|---|---|
| Table 1 | [行业构成](figures/table_1_sector_composition.csv) | 同文件 | 已完成 |
| Fig. 1 | [PNG](figures/figure_1_pairwise_correlations.png) · [SVG](figures/figure_1_pairwise_correlations.svg) | [相关性CSV](figures/pairwise_correlations.csv) | 已完成 |
| Fig. 2 | [PNG](../../../artifacts/research_v3_author/reports_current/figure2_daily_rv/figure_2_daily_log_rv.png) · [SVG](../../../artifacts/research_v3_author/reports_current/figure2_daily_rv/figure_2_daily_log_rv.svg) · [全范围PNG](../../../artifacts/research_v3_author/reports_current/figure2_daily_rv/figure_2_daily_log_rv_full_range.png) | [每日截面统计](../../../artifacts/research_v3_author/reports_current/figure2_daily_rv/daily_log_rv_cross_section.csv) | 已完成；正文图显式标注2020-02-03的40只零RV股票，全范围图保留审计 |
| Fig. 3 | [PNG](figures/figure_3_diurnal_rv.png) · [SVG](figures/figure_3_diurnal_rv.svg) | [日内RV CSV](figures/diurnal_log_rv.csv) | 已完成 |
| Fig. 4 / Table 2 | [PNG](../../../artifacts/research_v3_author/reports_current/commonality_daily_intraday/figure_4_daily_intraday_commonality.png) · [SVG](../../../artifacts/research_v3_author/reports_current/commonality_daily_intraday/figure_4_daily_intraday_commonality.svg) | [月度面板](../../../artifacts/research_v3_author/reports_current/commonality_daily_intraday/monthly_commonality_panel.csv) · [比较汇总](../../../artifacts/research_v3_author/reports_current/commonality_daily_intraday/comparison_summary.csv) | Eq. (5)-(6) RV水平；日频与三个日内频率同104月；支持日内更强更稳定 |
| Fig. 5 | [PNG](../../../artifacts/research_v3_author/reports_current/slot_commonality_corrected/figure_5_corrected.png) · [SVG](../../../artifacts/research_v3_author/reports_current/slot_commonality_corrected/figure_5_corrected.svg) | [回归明细](../../../artifacts/research_v3_author/reports_current/slot_commonality_corrected/stock_slot_regressions.csv) · [汇总](../../../artifacts/research_v3_author/reports_current/slot_commonality_corrected/slot_summary.csv) | 已按 Eq. (5)-(6) RV水平、算术平均市场RV、逐股×时段回归重算；不支持收盘最高 |
| Fig. 7 | [日频 PNG](../../../artifacts/research_v3_author/reports_current/figures7_8_daily/figure_7_daily.png) · [日频 SVG](../../../artifacts/research_v3_author/reports_current/figures7_8_daily/figure_7_daily.svg) · [日内 PNG](figures/figure_7_ols_monthly_delta_qlike.png) | [日频月度CSV](../../../artifacts/research_v3_author/reports_current/figures7_8_daily/figure_7_daily_monthly_qlike.csv) · [日内CSV](figures/ols_commonality_improvement.csv) | 日频与10/30/60分钟面板均已完成；日频Single在2026-03有极端QLIKE尾部 |
| Fig. 8 | [日频 PNG](../../../artifacts/research_v3_author/reports_current/figures7_8_daily/figure_8_daily.png) · [10m PNG](../../../artifacts/research_v3_author/reports_current/figure8_corrected/figure_8_10m.png) · [30m PNG](../../../artifacts/research_v3_author/reports_current/figure8_corrected/figure_8_30m.png) · [60m PNG](../../../artifacts/research_v3_author/reports_current/figure8_corrected/figure_8_60m.png) | [日频五分位](../../../artifacts/research_v3_author/reports_current/figures7_8_daily/figure_8_daily_quintiles.csv) · [日内股票明细](../../../artifacts/research_v3_author/reports_current/figure8_corrected/stock_commonality_and_oos_qlike.csv) | 四个频率均完成；日内市场增强改善不随共同性单调上升，日频亦无单调关系 |
| Fig. 9 | [PNG](../../../artifacts/research_v3_author/reports_current/figures9_10/figure_9_model_sensitivity.png) · [SVG](../../../artifacts/research_v3_author/reports_current/figures9_10/figure_9_model_sensitivity.svg) | [敏感度汇总](../../../artifacts/research_v3_author/reports_current/figures9_10/figure_9_importance_summary.csv) | 已读取现有60分钟Augmented五窗权重，无重训；LSTM当日日内输入贡献57.0% |
| Fig. 10 | [PNG](../../../artifacts/research_v3_author/reports_current/figures9_10/figure_10_own_market_interaction.png) · [SVG](../../../artifacts/research_v3_author/reports_current/figures9_10/figure_10_own_market_interaction.svg) | [部分依赖](../../../artifacts/research_v3_author/reports_current/figures9_10/figure_10_partial_dependence_summary.csv) · [交互汇总](../../../artifacts/research_v3_author/reports_current/figures9_10/figure_10_interaction_summary.csv) | 无重训；OLS交互为0，LSTM/MLP交互强度约0.74%/5.73%目标标准差 |
| Fig. 12 | [系数PNG](../../../artifacts/research_v3_author/reports_current/figure12_nextday_ols/figure_12_standardized_coefficients.png) · [系数SVG](../../../artifacts/research_v3_author/reports_current/figure12_nextday_ols/figure_12_standardized_coefficients.svg) · [消融PNG](../../../artifacts/research_v3_author/reports_current/figure12_lstm_ablation/figure_12_lstm_time_ablation.png) · [消融SVG](../../../artifacts/research_v3_author/reports_current/figure12_lstm_ablation/figure_12_lstm_time_ablation.svg) | [系数汇总](../../../artifacts/research_v3_author/reports_current/figure12_nextday_ols/coefficient_summary.csv) · [消融汇总](../../../artifacts/research_v3_author/reports_current/figure12_lstm_ablation/summary.csv) · [配对检验](../../../artifacts/research_v3_author/reports_current/figure12_lstm_ablation/paired_tests.json) | 三频率OLS系数与60分钟LSTM重训消融均完成；去开盘QLIKE恶化0.008358，为去收盘的约3.6倍，显著支持开盘预测价值更高 |

图表口径、异常样本和输入哈希见各链接目录中的报告与manifest；早期共同性图的说明见[图表说明](figures/REPORT.md)和[manifest](figures/manifest.json)。

## 探索或被替代图

| 目录/文件 | 状态 | 使用规则 |
|---|---|---|
| `reports_current/commonality/figure_5_slot_commonality.*` | 已被替代 | 旧log-RV/按月优先口径，不进入正文；使用`slot_commonality_corrected/figure_5_corrected.*` |
| `reports_current/commonality/figure_8_ols_commonality_quintiles.*` | 已被替代 | 旧探索口径，不进入正文；使用`figure8_corrected/figure_8_{10m,30m,60m}.*` |
| `figure_2_daily_log_rv_full_range.*` | 审计附件 | 正文使用标注异常日的主图；全范围版本仅用于异常核查 |

## 尚未生成的图片

次日核心结果、Figure 7/8四频率面板、Figure 9–10无重训解释图和Figure 12核心时段消融均已完成。尚未生成的扩展图包括：未见股票迁移、共同性驱动因素与网络深度稳健性。
