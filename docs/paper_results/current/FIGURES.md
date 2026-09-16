# 当前论文图表与图片索引

更新：2026-09-16。PNG用于预览，SVG用于论文排版，CSV用于复算。正文只使用下表明确列出的“采用”版本；同名早期探索图不得替代corrected版本。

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
| Fig. 7 | [PNG](figures/figure_7_ols_monthly_delta_qlike.png) · [SVG](figures/figure_7_ols_monthly_delta_qlike.svg) | [OLS改善](figures/ols_commonality_improvement.csv) | 三个分钟频率均有OLS三方案；日频面板未做 |
| Fig. 8 | [10m PNG](../../../artifacts/research_v3_author/reports_current/figure8_corrected/figure_8_10m.png) · [30m PNG](../../../artifacts/research_v3_author/reports_current/figure8_corrected/figure_8_30m.png) · [60m PNG](../../../artifacts/research_v3_author/reports_current/figure8_corrected/figure_8_60m.png) | [股票明细](../../../artifacts/research_v3_author/reports_current/figure8_corrected/stock_commonality_and_oos_qlike.csv) · [五分位汇总](../../../artifacts/research_v3_author/reports_current/figure8_corrected/quintile_summary.csv) | 已按全样本 Eq. (5)-(6) 共同性和股票内 OOS 观测等权重算；市场增强改善不随共同性单调上升 |
| Fig. 12 | [PNG](../../../artifacts/research_v3_author/reports_current/figure12_nextday_ols/figure_12_standardized_coefficients.png) · [SVG](../../../artifacts/research_v3_author/reports_current/figure12_nextday_ols/figure_12_standardized_coefficients.svg) | [五窗系数](../../../artifacts/research_v3_author/reports_current/figure12_nextday_ols/coefficients_by_window.csv) · [汇总](../../../artifacts/research_v3_author/reports_current/figure12_nextday_ols/coefficient_summary.csv) · [收盘排名](../../../artifacts/research_v3_author/reports_current/figure12_nextday_ols/closing_slot_ranks.csv) | OLS Augmented三频率；报告`beta×训练样本标准差`；开盘首段最大，不支持收盘系数最大 |

图表口径、异常样本和输入哈希见各链接目录中的报告与manifest；早期共同性图的说明见[图表说明](figures/REPORT.md)和[manifest](figures/manifest.json)。

## 探索或被替代图

| 目录/文件 | 状态 | 使用规则 |
|---|---|---|
| `reports_current/commonality/figure_5_slot_commonality.*` | 已被替代 | 旧log-RV/按月优先口径，不进入正文；使用`slot_commonality_corrected/figure_5_corrected.*` |
| `reports_current/commonality/figure_8_ols_commonality_quintiles.*` | 已被替代 | 旧探索口径，不进入正文；使用`figure8_corrected/figure_8_{10m,30m,60m}.*` |
| `figure_2_daily_log_rv_full_range.*` | 审计附件 | 正文使用标注异常日的主图；全范围版本仅用于异常核查 |

## 尚未生成的图片

次日核心结果、SHAR/HARQ/SARIMA稳健性表、Intraday2Daily XGBoost九项和次日LSTM八项已完成。尚未生成：Figure 9–10的MLP特征/交互敏感度、Figure 12重训消融、未见股票迁移、共同性驱动因素与网络稳健性图表。
