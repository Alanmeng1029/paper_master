# 模型来源与复现标签

所有预测、图表和报告必须携带下表的 `provenance` 字段。

| 模型 | 主要规格来源 | 标签 | 实现边界 |
|---|---|---|---|
| HAR-D | `IntradayVoltility/hf_hard.py` | `author_code` | Rust 特征 + Python 线性拟合 |
| OLS | `IntradayVoltility/hf_linear.py` | `author_code` | Rust 特征 + Python 作者正规方程 |
| LASSO | `IntradayVoltility/hf_lasso.py` | `author_code` | Rust 特征 + Python sklearn 等价坐标下降；论文 5 折 CV 与作者固定 alpha 分开报告 |
| MLP | `IntradayVoltility/hf_dnn.py` | `author_code` | Rust 特征 + Python/PyTorch；论文架构差异另列 |
| XGBoost | 论文附录 B.1 | `paper_appendix_B_supplement` | 无作者公开脚本；参数为 lr=0.1、depth=10、最多 2,000 树、early stop=10 |
| LSTM | 论文附录 B.1 | `paper_appendix_B_supplement` | 无作者公开脚本 |
| SARIMA | 论文 §5.1.1 | `paper_supplement` | 日频为ARIMA(1,1,1) Single；固定窗参数、逐日加入已观测RV后作一步预测；无作者脚本 |
| SHAR / HARQ | 论文 Eq. (25)-(28) | `paper_supplement` | 半方差取对数、RQ保留水平并构造交互；Augmented加市场HAR波动通道；无作者脚本 |

`author_code` 不意味着 A 股数值可与美股表格逐项相同；固定池、交易时段和样本期均是
明确的 A 股适配。`paper_appendix_B_supplement` 不得写成作者代码复现。
