# 固定 81 基线：代码、特征与训练审计

审计日期：2026-09-12。适用协议：`author_code_a_share_v1`；作者公开代码为主，
A 股市场时钟适配见 [`README.md`](README.md)。本文件只判定当前实现能否作为正式
固定池基线，不把动态 Liquid100、CSI300 或旧 V2 的结果混入结论。

## 已落盘的基线定义

正式成员表为 `artifacts/research_v3_author/reference/fixed_universe/members.parquet`，
`universe_id=a_share_global_liquidity81`，共有 81 只股票。其选择步骤固定为：

1. 在 2018-01-02--2026-08-28 的全部可观测交易日，按 10 分钟区间成交额求每只
   股票的总成交额，再除以完整交易日日数；
2. 取全样本前 100 名；
3. 要求覆盖第一个和最后一个研究日；
4. 允许最长不超过 20 个交易日的内部空档，以匹配作者先前向填充再建模的规则；
5. 不补足被剔除的名字。因此得到 81，而不是人为补齐为 100。

`global_top100_audit.parquet` 是全部候选的可审计记录；`exclusions.parquet` 记录
14 个端点覆盖失败与 5 个内部空档过长的剔除项。该选择有全样本/幸存者特征，是有意
对齐论文的固定池设计，不能解释成逐月可投资的 Liquid100。

## 历史阻断项及已实施的处置

| 严重度 | 位置 | 发现 | 正式基线处置 |
|---|---|---|---|
| 阻断 | `rust/src/observations_v3.rs` | 只识别动态池，且扫描全部 1,197 只股票 | 增加显式 `fixed` 池，读取成员表，只处理并只输出 81 只；市场变量仅由这 81 只构成。 |
| 阻断 | `scripts/train_author_v3_rust_ols_stream.py` | 用 `is_member.any()` 选“曾经入池”的股票 | 固定池训练以 `members.parquet` 的精确清单为唯一来源，并断言观测股票集合完全相等。旧脚本不得用于正式结果。 |
| 阻断 | `scripts/train_author_v3_rust_har.py` | 不检查成员清单，直接拼接完整 `features_rust` | 停用为正式入口；重写为与固定清单绑定的流式训练入口。 |
| 高 | `rust/src/features_v3.rs` | 不验证单股票、排序、连续网格和每日槽位 | 特征生产前拒绝乱序、重复键、跨股票输入和错误时钟。 |
| 高 | `src/intraday_volatility/author_models.py` | `target` 按原始 `observed` 掩码过滤，和作者“先 ffill、再 `shift(-1)`”不一致 | 标记为旧 Python 对照代码，不能作正式训练或标签来源。 |
| 中 | `scripts/train_author_v3_rust_har.py` | 使用 sklearn `LinearRegression`，作者线性脚本显式使用 `inv(X'X)X'y` | OLS/HAR 统一 Python normal equation；奇异矩阵是失败而非静默换算法。 |
| 中 | `rust/src/features_v3.rs` | 只接受 `ols/lasso/har`，MLP 与 XGBoost 的特征语义等同 OLS | 加入 `mlp`、`xgboost` 特征别名；XGBoost 标注为论文补充。 |

## 已确认正确、应保留的实现

- 区间基础层有 2,101 个日分区、82,709,568 行、1,197 个证券；迁移校验已检查键、
  RV 非负和 V2 RV 数值一致性。它是可复用原始统计层，不是旧特征结论。
- Rust observation 的变换顺序（全序列前向填充、逐股全样本 0.1%/99.9% 截尾、
  `log(RV+1e-16)`）与作者公开脚本一致；全样本截尾必须在正式 manifest 和报告中
  标为有前视的作者设定。
- Rust OLS/LASSO 的连续滞后按 `i+1-p..=i` 生成，含当前 `RV_t`，目标为下一连续
  网格点 `RV_{t+h}`；午休和隔夜可以连接目标，分钟收益不会跨会话连接。
- HAR 已采用作者当前值、滚动平均和日内构造；增广 HAR 仅增加市场滚动/日内项，
  不增加当期市场项。

## 固定基线的正式接口

正式 observation 输出目录为 `artifacts/research_v3_author/observations_fixed81_zero_flags/`，
而非现有 `observations_rust/`。每次运行须具备：

- 仅 81 个 `stock=<ts_code>/observations.parquet`，与成员表集合双向相等；
- 统一 `manifest.json`，绑定成员表、区间分片、Rust 二进制/源代码、配置和时钟；
- 市场列为固定 81 只已变换 log RV 的包含自身等权平均；
- 每个股票固定为 2,101 日乘目标频率的连续网格，并保留 `is_observed` 仅供审计，
  不能再用它额外剔除作者标签；
- Rust 按窗口临时分块输出模型特征给 Python，永久保留预测、模型元数据和小型验收样本，
  不落全量宽特征矩阵。

## 禁止作为正式基线的旧产物

| 资产/入口 | 状态 | 原因 |
|---|---|---|
| `observations_rust/` | 已删除 | 动态 Liquid100 名单，不是固定 81。 |
| `features_rust/` | 已删除 | 来自动态 observation，且完整宽表不符合新版磁盘策略。 |
| `experiments_rust/` | 已删除 | 输入池和训练来源不受固定成员表约束。 |
| `prepared/`、`author_models.py` | 已删除 | 标签过滤与固定池逻辑均不满足正式规则。 |
| V2 特征与实验 | 历史记录 | 已确认不等价于作者 v3 特征定义。 |

## 继续生产前的验收门

1. Rust fixed observation 的 81 股票库存、成员表哈希、市场变量和 Python 独立小样本
   必须一致；
2. 特征必须验证 `RV_t -> RV_{t+h}`、午休/隔夜目标、20 日连续滞后含当前值、HAR
   窗口和 LASSO 的 RV+return 顺序；
3. 训练入口必须拒绝缺/多股票、旧动态 observation、输入/配置指纹变化和非完整
   checkpoint；
4. 在一个股票、一个 OOS 窗口的 Rust/Python 数值对照通过后，才报告并启动 81 股票
   全量 observation、特征临时分块和训练。

当前结论：固定81成员、30分钟观测及Rust特征已完成核验；OLS/HAR六项及LASSO两项
非零样本协议全量通过独立样本验收。旧训练代码不能作baseline；LASSO Single的
极端预测与4个未收敛拟合另见LASSO执行记录，不静默裁剪或改变作者参数。
MLP已强制MPS，Universal真实数据五窗全量已完成并通过独立验收；MLP Augmented、其他频率与论文扩展仍未完成。
