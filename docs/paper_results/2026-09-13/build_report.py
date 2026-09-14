from pathlib import Path
import json, csv, hashlib, shutil
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).resolve().parent; R=O.parents[2]; S=O/'sources'
inputs=['horizon=30/summary.json','horizon=30/manifest.json','horizon=30/mcs.json','horizon=30/dm.json','commonality/commonality_regressions.csv','commonality/diurnal_log_rv.csv','commonality/ols_commonality_improvement.csv','commonality/pairwise_correlations.csv']
for f in inputs:
 assert (S/f).is_file(), f
def rows(f): return list(csv.DictReader((O/'sources'/f).open()))
def table(headers, data):return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,r))+' |' for r in data])
def save(fig,n):
 for ext in ['png','svg']:fig.savefig(O/f'{n}.{ext}',dpi=180,bbox_inches='tight')
 plt.close(fig)
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
a=json.loads((O/'sources/horizon=30/summary.json').read_text()); by={x['candidate']:x for x in a}; mcs=json.loads((O/'sources/horizon=30/mcs.json').read_text())['included']
assert len(a)==10 and all(x['n']==696314 and x['symbols']==81 for x in a)
fig,axs=plt.subplots(1,2,figsize=(12,5.6),layout='constrained'); labels=[x['candidate'].replace('_',' ').upper() for x in a]
for ax,key,title in zip(axs,['qlike','log_mse'],['QLIKE (log scale)','Log MSE']):
 vals=[x[key] for x in a];ax.barh(labels,vals,color=['#137c8b' if x['candidate'].startswith('mlp') else '#8199b1' for x in a]);ax.invert_yaxis();ax.set_title(title);ax.grid(axis='x',alpha=.15)
 if key=='qlike':ax.set_xscale('log');ax.set_xlim(.15,15)
 else:ax.set_xlim(0,.68)
 for i,v in enumerate(vals):ax.text(v*1.025,i,f'{v:.4f}',va='center',fontsize=9)
fig.suptitle('30-minute forecast comparison | fixed81 | preliminary');save(fig,'figure_prediction')
c=rows('commonality/commonality_regressions.csv');out=[]
fig,ax=plt.subplots(figsize=(10,4.2),layout='constrained')
for h in [10,30,60]:
 for sample in ['complete_observation','origin_nonzero']:
  rr=[r for r in c if int(r['horizon_minutes'])==h and r['sample']==sample and r['aggregation']=='month' and r['status']=='estimated']; months=sorted({r['period'] for r in rr}); vals=[np.mean([float(r['adjusted_r_squared']) for r in rr if r['period']==m]) for m in months]
  assert len(rr)==81*len(months)
  out.append([h,sample,len(months),np.mean(vals),np.std(vals,ddof=1)])
  if sample=='complete_observation':ax.plot(months,vals,label=f'{h}-min')
ax.set_xticks(months[::12]);ax.set_ylabel('Stock-equal adjusted R²');ax.set_title('Monthly commonality');ax.legend(ncol=3);ax.grid(alpha=.2);save(fig,'figure_monthly_commonality')
fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
for i,s in enumerate(['complete_observation','origin_nonzero']):
 rr=[r for r in out if r[1]==s];ax.bar(np.arange(3)+(i-.5)*.34,[r[3] for r in rr],.34,label=['Complete observations','Origin nonzero'][i])
ax.set_xticks(range(3),['10-min','30-min','60-min']);ax.set_ylim(0,.65);ax.set_ylabel('Mean monthly adjusted R²');ax.legend();ax.set_title('Commonality and zero-RV sensitivity');save(fig,'figure_commonality_summary')
d=rows('commonality/diurnal_log_rv.csv');fig,axs=plt.subplots(1,3,figsize=(12,3.6),layout='constrained')
for ax,h in zip(axs,[10,30,60]):
 rr=sorted([r for r in d if int(r['horizon_minutes'])==h],key=lambda r:int(r['slot']));x=np.arange(1,len(rr)+1);ax.plot(x,[float(r['mean_log_rv']) for r in rr],marker='o',ms=3);ax.fill_between(x,[float(r['p25']) for r in rr],[float(r['p75']) for r in rr],alpha=.18);ax.set_title(f'{h}-min');ax.set_xlabel('Within-day slot');ax.set_ylabel('log RV');ax.grid(alpha=.2)
fig.suptitle('Diurnal log RV | shading: observation interquartile range');save(fig,'figure_diurnal')
d=rows('commonality/ols_commonality_improvement.csv');fig,ax=plt.subplots(figsize=(10,4.3),layout='constrained')
for group,label in [('single_minus_universal','Universal - Single'),('universal_minus_augmented','Augmented - Universal'),('single_minus_augmented','Augmented - Single')]:
 rr=sorted([r for r in d if r['kind']=='monthly_delta' and r['group']==group and r['horizon_minutes']=='30'],key=lambda r:r['period']);xx=[r['period'] for r in rr];ax.plot(xx,[-float(r['value']) for r in rr],label=label)
ax.set_xticks(xx[::6]);ax.axhline(0,color='black',lw=.8);ax.set_ylabel('ΔQLIKE (negative = improvement)');ax.set_title('30-minute OLS monthly differences | original-paper sign');ax.legend(fontsize=9);ax.grid(alpha=.2);save(fig,'figure_ols_delta')
q=lambda k:by[k]['qlike']; gain=lambda old,new:100*(q(old)-q(new))/q(old)
t2=table(['频率','主样本均值','月度均值标准差','当期非零均值','敏感性月度标准差','月份'],[[f'{h}分钟',f'{out[i*2][3]:.6f}',f'{out[i*2][4]:.6f}',f'{out[i*2+1][3]:.6f}',f'{out[i*2+1][4]:.6f}',out[i*2][2]] for i,h in enumerate([10,30,60])])
t3=table(['模型','方案','log MSE','QLIKE','阶段5% MCS'],[[model.upper(),scheme.title(),f'{by[model+"_"+scheme]["log_mse"]:.6f}',f'{q(model+"_"+scheme):.6f}','入选' if model+'_'+scheme in mcs else '未入选'] for model,schemes in [('har',['single','universal','augmented']),('ols',['single','universal','augmented']),('lasso',['single','universal']),('mlp',['universal','augmented'])] for scheme in schemes])
dm=json.loads((O/'sources/horizon=30/dm.json').read_text()); selected=[r for r in dm if r['primary'] and (r['left'],r['right']) in [('mlp_augmented','mlp_universal'),('ols_augmented','ols_universal'),('har_augmented','har_universal')]]
tdm=table(['left','right','DM统计量','双侧p值'],[[r['left'],r['right'],f'{r["dm_stat"]:.4f}',f'{r["pvalue"]:.6g}'] for r in selected])
report=f'''# 论文初步结果：固定81股票的共同性与30分钟预测

结果快照：{datetime.now().astimezone().isoformat(timespec='seconds')}。这是供论文写作的阶段结果稿，尚非完整论文或最终模型排名。

参照：[Volatility Forecasting Markdown.md](../../../../备选论文/Volatility%20Forecasting%20Markdown.md)，§3–4、§6.2、表2–3及图3–4、7。A股60分钟对应本地交易时段适配，不等于美股65分钟。

## 1. 已完成的实验与证据边界

- 数据：2018-01-02至2026-08-28，2,101交易日；固定81股票；10/30/60分钟观测、零值标记、市场序列已完成。
- 30分钟：HAR与OLS各3方案、LASSO两方案、MLP两方案，共10项；MLP Universal/Augmented各5窗，独立MPS验收均在。共同样本696,314条、81股票，标签逐值一致且零键丢弃。
- 共同性：三个频率的月度逐股票回归、相关性分布及日内RV描述统计已完成。
- 60分钟：发现OLS/HAR六项及LASSO Single的预测与manifest；其余仍有分窗产物，尚未见该频率完整共同样本报告，故不纳入本稿主表。10分钟尚未见完整正式模型报告。目录存在或试产完成不能替代全量验收。
- 尚缺：其他频率完整模型矩阵、XGBoost/LSTM/SARIMA等论文补充模型、日频、Intraday2Daily、解释性及迁移/规模实验；RU尚未在本稿交付，RU-TC缺bid/ask。

## 2. 表2：月度平均共同性（对应原文表2，部分列）

{t2}

先在每个股票×月份估计adjusted R²，再对81股票等权，最后计算104个月的均值与样本标准差（ddof=1）。原有commonality_summary.csv中的std是股票×月份离散度，不能直接充当原文表2的Std列。本表由回归明细重新汇总。未计算原文Corr with VIX列；不以其他指标冒充VIX。

![月度共同性](figure_monthly_commonality.png)

图1（对应原文图4）：完整观测主样本的月度股票等权adjusted R²，横轴为实际年月。

![共同性汇总](figure_commonality_summary.png)

图2：仅剔除当期零RV的敏感性对照，不使用未来标签筛选。共同性随区间长度上升；目前数值不支持开题报告中“A股共同性更高”的预设，且跨市场样本、价格源及预处理不同，不能直接作严格高低检验。

## 3. 表3 Panel A：30分钟样本外预测（阶段矩阵）

{t3}

股票内先对测试期平均，再对股票等权；两项损失均越低越好。HAR为本项目作者HAR-D实现。没有作者Augmented LASSO产物，不补造该行；10/60分钟及日频未验收的单元格留待后续表格扩展。MCS为当前10项候选的条件结果，非最终赢家；LASSO Single的极端QLIKE不能因入选MCS而忽略。

![预测比较](figure_prediction.png)

图3：保留全部候选及极端值；左侧QLIKE用对数轴，右侧log MSE用线性轴。

当前MLP Universal的QLIKE最低（{q('mlp_universal'):.6f}），较OLS Augmented低{gain('ols_augmented','mlp_universal'):.2f}%。OLS与HAR的Augmented相对Universal分别降低{gain('ols_universal','ols_augmented'):.2f}%、{gain('har_universal','har_augmented'):.2f}%；MLP Augmented相对Universal反而增加{-gain('mlp_universal','mlp_augmented'):.2f}%。因此“市场特征对所有模型都改善”的结论不成立，差异大小与统计显著性应分别报告。

### 条件性DM检验摘录

{tdm}

负DM有利于left；主HAC带宽40个30分钟bin，双侧p值未作多重比较校正。时间聚合权重与主表全期股票等权略有不同。完整DM/MCS与输入清单保存在sources/horizon=30/。

![OLS差值](figure_ols_delta.png)

图4（对应原文图7）：已将原CSV“旧方案减新方案”的改善量取负，统一为原文“新方案减旧方案”，负值代表改善。

## 4. 日内波动描述（对应原文图3）

![日内RV](figure_diurnal.png)

图5：按频率分面，横轴为各频率自身时段序号，不把不同时长的slot误当同一时钟；阴影为观测四分位范围，不是均值置信区间。

## 5. 原文图表覆盖与待补项

| 原文位置 | 当前交付 | 边界 |
|---|---|---|
| 表1 行业构成 | 现有行业CSV保留 | 分类标准需核对，不能直接称GICS复现 |
| 表2 共同性 | 本稿表2 | 缺VIX相关列和日频 |
| 表3 Panel A | 本稿表3 | 仅30分钟已验收10项 |
| 表3 Panel B | 未交付 | RU待计算；RU-TC缺行情 |
| 图1 相关性 | 原始CSV与已有图保留 | 仅log RV，缺原文收益对照，不称完整复现 |
| 图2 日频时序 | 未完成 | 不用日内图替代 |
| 图3、4、7 | 本稿图5、1、4 | A股适配，图7符号已对齐 |
| 图5 时段共同性 | 暂不纳入正文 | 旧生成器按时段合并股票回归，应改逐股票回归后平均并报告标准差 |
| 图8 共同性分组 | 原图仅探索资产 | 分组与权重尚需针对原文独立核对 |
| 图9及后续扩展 | 待完成 | 不以设计方案当结果 |

## 6. 必须随结果保留的限制

全历史固定股票池及全样本截尾含前视/生存者偏差；主预测样本条件于当前和目标RV均非零，是明确的作者偏离。共同性主样本不施加预测标签非零条件。不能把本结果称为无前视交易回测，也不能据阶段MLP结果断言全套论文复现完成。

## 7. 可复现性

本目录sources/冻结本次实际使用的JSON/CSV，manifest.json记录SHA256；build_report.py可从这些冻结输入重绘。报告生成只读取现有结果，不触发训练或改变生产预测。
'''
(O/'REPORT.md').write_text(report)
(O/'table2_monthly_commonality.json').write_text(json.dumps(out,indent=2))
(O/'manifest.json').write_text(json.dumps({'snapshot_time':datetime.now().astimezone().isoformat(),'inputs':{f:hashlib.sha256((O/'sources'/f).read_bytes()).hexdigest() for f in inputs},'scope':'30-minute verified comparison; 10/30/60 descriptive commonality','table2_std':'std across monthly stock-equal means, ddof=1'},indent=2))
print(O/'REPORT.md')
