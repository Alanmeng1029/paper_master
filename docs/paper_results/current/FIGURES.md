# 当前论文图表与表格

图像文件在同目录的 [figures/](figures/)；PNG 用于预览，SVG 用于论文排版，CSV 用于复算。

| 原论文对应项 | 当前文件 | 底层数据 | 状态 |
|---|---|---|---|
| Table 1 | [行业构成](figures/table_1_sector_composition.csv) | 同文件 | 已完成 |
| Fig. 1 | [PNG](figures/figure_1_pairwise_correlations.png) · [SVG](figures/figure_1_pairwise_correlations.svg) | [相关性CSV](figures/pairwise_correlations.csv) | 已完成 |
| Fig. 3 | [PNG](figures/figure_3_diurnal_rv.png) · [SVG](figures/figure_3_diurnal_rv.svg) | [日内RV CSV](figures/diurnal_log_rv.csv) | 已完成 |
| Fig. 4 / Table 2 | [PNG](figures/figure_4_monthly_commonality.png) · [SVG](figures/figure_4_monthly_commonality.svg) | [共同性汇总](figures/commonality_summary.csv) | 已完成，三个分钟频率 |
| Fig. 5 | [PNG](../../../artifacts/research_v3_author/reports_current/slot_commonality_corrected/figure_5_corrected.png) · [SVG](../../../artifacts/research_v3_author/reports_current/slot_commonality_corrected/figure_5_corrected.svg) | [回归明细](../../../artifacts/research_v3_author/reports_current/slot_commonality_corrected/stock_slot_regressions.csv) · [汇总](../../../artifacts/research_v3_author/reports_current/slot_commonality_corrected/slot_summary.csv) | 已按 Eq. (5)-(6) RV水平、算术平均市场RV、逐股×时段回归重算；不支持收盘最高 |
| Fig. 7 | [PNG](figures/figure_7_ols_monthly_delta_qlike.png) · [SVG](figures/figure_7_ols_monthly_delta_qlike.svg) | [OLS改善](figures/ols_commonality_improvement.csv) | 三个分钟频率均有OLS三方案；10分钟仍不是完整模型矩阵 |
| Fig. 8 | [10m PNG](../../../artifacts/research_v3_author/reports_current/figure8_corrected/figure_8_10m.png) · [30m PNG](../../../artifacts/research_v3_author/reports_current/figure8_corrected/figure_8_30m.png) · [60m PNG](../../../artifacts/research_v3_author/reports_current/figure8_corrected/figure_8_60m.png) | [股票明细](../../../artifacts/research_v3_author/reports_current/figure8_corrected/stock_commonality_and_oos_qlike.csv) · [五分位汇总](../../../artifacts/research_v3_author/reports_current/figure8_corrected/quintile_summary.csv) | 已按全样本 Eq. (5)-(6) 共同性和股票内 OOS 观测等权重算；市场增强改善不随共同性单调上升 |

图表口径、异常样本和输入哈希见 [图表说明](figures/REPORT.md) 与 [manifest](figures/manifest.json)。

尚未完成：日频 RV 及日频共同性图、特征/交互敏感度、未见股票迁移、Intraday2Daily、情绪与网络稳健性图表。
