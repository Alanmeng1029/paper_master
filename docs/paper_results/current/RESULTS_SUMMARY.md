# 固定81实验结果总览

更新：2026-09-17。本页汇总当前冻结实验结果；机器可读明细、DM、MCS、RU和输入指纹仍以`artifacts/research_v3_author/reports_current/`为准。

## 下一block预测（Table 3）

| 频率 | 冻结候选数 | 共同样本 | 最低QLIKE | 最低log MSE | 最高RU |
|---|---:|---:|---|---|---|
| 10分钟 | 13 | 2,085,481 | LSTM Universal 0.311589 | LSTM Augmented 0.500853 | LSTM Universal 3.278842% |
| 30分钟 | 16 | 696,314 | LSTM Augmented 0.207424 | LSTM Universal 0.323078 | LSTM Augmented 3.517645% |
| 60分钟 | 16 | 348,252 | LSTM Augmented 0.177562 | LSTM Augmented 0.279026 | LSTM Augmented 3.589965% |

当前Table 3完成61/68个原论文单元。缺少的7项不是活动待办：10分钟XGBoost三项已停止测试；四个频率的Augmented LASSO没有可核验作者入口，按研究边界留空。因此主比较集合冻结为10/30/60分钟的13/16/16项和Daily2Daily的16项。

## 次日全天预测（Table 5–6）

| 面板 | 完成度 | 当前结论 |
|---|---:|---|
| Table 5 Intraday2Daily | 45/48 | 10/30/60分钟最低QLIKE均为LSTM Augmented：0.111124/0.109556/0.108330 |
| Table 5 无交易成本RU | 45/48 | LSTM Augmented三个频率最高：3.753279%/3.756822%/3.760375% |
| Table 6 SHAR/HARQ | 24/24 | 日内输入未改善A股次日预测；18组log MSE比较均显著支持日频输入 |
| Table 6 MCS与RU | 24/24 | 分任务MCS和Eq. (21)无交易成本RU已独立复算 |

Table 5余下三项同样是无可核验入口的Augmented LASSO。RU-TC因没有bid/ask价差数据而不可计算，不作为待训练任务。

## 行业池化扩展

30分钟扩展在15个非单例行业的69只股票、592,783个共同预测键上比较市场与leave-one-out行业信息。Market/Industry LSTM Augmented的股票等权QLIKE分别为0.212756/0.214828，log-MSE为0.330654/0.340574；行业减市场的QLIKE差为0.001878，DM p=0.0131，5% MCS只保留Market LSTM Augmented。对应OLS的QLIKE为0.314846/0.317803，排序一致。行业LSTM明显优于行业OLS，但静态行业平均没有替代市场共同因子。完整结果见[行业池化扩展](RESULTS_INDUSTRY_POOLING.md)。

## 当前可写结论

1. 固定81 A股样本中，日内波动共同性显著强于日频共同性，但收盘时段不是共同性最高点。
2. LSTM在三个下一block频率的冻结候选中均领先：10分钟Universal最好，30/60分钟Augmented最好。
3. LSTM在次日任务中相对MLP具有一致方向优势，但显著性依赖损失函数、频率和方案。
4. 市场RV对OLS/HAR有帮助，但没有普遍改善MLP；Augmented并非所有模型和频率都更好。
5. SHAR/HARQ、HAR、OLS和LASSO没有从日内拆分中获得稳定的次日预测增益，极端低估尾部会显著放大QLIKE。
6. Figure 9显示LSTM的敏感度主要来自个股通道和当日日内时段；Figure 10显示个股收盘RV与市场RV交互较弱，不足以单独解释神经网络优势。
7. Figure 12的60分钟LSTM重训消融显示，移除开盘60分钟使QLIKE恶化0.008358，为移除收盘的约3.6倍；开盘相对收盘的日度配对DM p值为7.70e-10，因此不支持“收盘比开盘更有预测价值”。
8. 30分钟69股扩展中，行业增强LSTM显著优于行业增强OLS，但市场增强LSTM仍显著优于行业增强LSTM；静态行业共同信息不能取代市场共同因子。

## 明确未覆盖的扩展实验

未见股票迁移（Table 4）、共同性驱动因素、市场与行业双因子输入和网络深度稳健性仍未完成，均属于扩展实验。行业单因子OLS/LSTM扩展已经完成。多seed按当前研究决定不做；Figure 7–10及Figure 12核心消融已补齐。
