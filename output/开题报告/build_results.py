"""从已完成实验CSV生成开题结尾图表；不重训、不改变评价口径。"""
from pathlib import Path
import csv, hashlib, json, os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/proposal-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
SRC=ROOT/'artifacts/research_v3_author/causal_clip_offset_origin_only_inference_30m'
FIG=OUT/'figures'; FIG.mkdir(exist_ok=True)
font=FontProperties(fname='/System/Library/Fonts/STHeiti Light.ttc')
rows=list(csv.DictReader((SRC/'group_ci.csv').open()))
windows=list(csv.DictReader((SRC/'window_score.csv').open()))
def row(c,d,g=None):
    return next(r for r in rows if r['comparison']==c and r['dimension']==d and (g is None or r['group']==g))
def value(r): return float(r['point_qlike_improvement'])
def summary(r): return f"{value(r):+.6f} | [{float(r['ci_low']):+.6f}, {float(r['ci_high']):+.6f}]"
def save(fig,name):
    fig.tight_layout()
    for ext in ['png','pdf']: fig.savefig(FIG/f'{name}.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)
def decorate(ax,xlabel):
    ax.axvline(0,color='#777777',lw=.8)
    ax.set_xlabel(xlabel,fontproperties=font,fontsize=11)
    ax.spines[['top','right','left']].set_visible(False)
    ax.grid(axis='x',alpha=.18)
    ax.tick_params(labelsize=10)
base='baseline_market_increment'; q='q01_market_increment'
allrows=[row(base,'all'),row(q,'all')]
fig,ax=plt.subplots(figsize=(6.4,3.3))
for i,r in enumerate(allrows):
    p=value(r); ax.errorbar(p,1-i,xerr=[[p-float(r['ci_low'])],[float(r['ci_high'])-p]],fmt='o',color=['#315C85','#B56838'][i],capsize=5,ms=7)
ax.set_yticks([1,0],['旧偏移','训练期分位数偏移'],fontproperties=font)
ax.set_ylim(-.6,1.6); decorate(ax,'市场信息增量 Δ（点与95%日期块区间）'); save(fig,'result_01_overall')
fig,ax=plt.subplots(figsize=(6.4,3.3))
for c,label,color in [(base,'旧偏移','#315C85'),(q,'训练期分位数偏移','#B56838')]:
    rs=sorted([r for r in windows if r['comparison']==c],key=lambda r:int(r['window']))
    ax.plot(range(1,6),[float(r['stock_equal_improvement']) for r in rs],marker='o',label=label,color=color)
ax.axhline(0,color='#777777',lw=.8); ax.set_xticks(range(1,6)); ax.set_xlabel('测试窗口（按时间排序）',fontproperties=font)
ax.set_ylabel('市场信息增量 Δ',fontproperties=font); ax.legend(prop=font,frameon=False); ax.spines[['top','right']].set_visible(False); ax.grid(alpha=.18); save(fig,'result_02_windows')
groups=['高组（池内）','中组（池内）','低组（池内）']
fig,ax=plt.subplots(figsize=(6.4,3.3))
for c,label,color,shift in [(base,'旧偏移','#315C85',.12),(q,'训练期分位数偏移','#B56838',-.12)]:
    for i,g in enumerate(groups):
        r=row(c,'liquidity_group',g); p=value(r)
        ax.errorbar(p,2-i+shift,xerr=[[p-float(r['ci_low'])],[float(r['ci_high'])-p]],fmt='o',color=color,capsize=4,label=label if i==0 else None)
ax.set_yticks([2,1,0],['高流动性','中流动性','低流动性'],fontproperties=font)
ax.set_ylim(-.6,2.9); ax.legend(prop=font,frameon=False,loc='upper right',fontsize=9); decorate(ax,'市场信息增量 Δ（池内探索性分组）'); save(fig,'result_03_liquidity')
text='''## 第20页：已完成实验——总体增量与口径敏感性

已完成固定81股的模型预测、训练期截尾重训、未来零目标补推断及目标偏移敏感性。这里选取与开题问题最直接相关的30分钟LSTM五窗口结果；其他期限、模型和历史池试产保留在实验报告。

统一样本：81股、1,081个测试日、696,861个原始可观测目标键（含883个补评零目标）。两方案均训练期截尾；冻结各自模型后补做推断，训练资格仍排除零目标。

![总体市场信息增量](figures/result_01_overall.png)

| 目标处理方案 | 股票等权市场增量 | 5日日期块95%区间 |
|---|---:|---|
'''
for label,r in zip(['旧偏移','训练期正RV的1%分位数偏移'],allrows): text+=f'| {label} | {summary(r)} |\n'
text+='''
结论：两种处理下区间均跨零；模型预测分数改善与市场通道增量增强并非同一结论。Δ为Universal减Augmented的原始目标分数差，正值更好；真实零目标使用有定义的Gaussian分数，不能直接计算其标准QLIKE绝对值。

## 第21页：已完成实验——跨窗口方向不稳定

![五窗口市场信息增量](figures/result_02_windows.png)

| 测试窗口 | 旧偏移 | 分位数偏移 |
|---|---:|---:|
'''
for w in range(5):
    vals=[float(next(r for r in windows if int(r['window'])==w and r['comparison']==c)['stock_equal_improvement']) for c in [base,q]]
    text+=f'| {w+1} | {vals[0]:+.6f} | {vals[1]:+.6f} |\n'
text+='''
结论：旧偏移3/5窗口为正，分位数偏移2/5窗口为正。不能仅凭合并均值宣称跨时期稳定有效。本图使用补评后的完整共同资格，与旧键图的数值略有不同。

## 第22页：已完成实验——流动性异质性与后续验证

![流动性分组市场信息增量](figures/result_03_liquidity.png)

| 池内历史流动性 | 旧偏移增量 | 分位数偏移增量 |
|---|---:|---:|
'''
for g in groups: text+=f'| {g} | {value(row(base,"liquidity_group",g)):+.6f} | {value(row(q,"liquidity_group",g)):+.6f} |\n'
text+='''
结论：当前样本内高流动性组的点估计较高，中低组对口径更敏感。分组与偏移设计均为已查看测试结果后的探索性分析，不代表全A股，也不能推断板块或流动性的因果作用。

下一步：冻结核心协议后检验LOO与去季节化、历史池同架构对照及未接触时期验证。

### 三页共同数据来源

- 原始CSV：`../../artifacts/research_v3_author/causal_clip_offset_origin_only_inference_30m/group_ci.csv` 与 `window_score.csv`。
- 原始报告：同目录 `REPORT.md`；图表由本目录 `build_results.py` 直接生成。
- 5日同步日期块、5,000次重采样；图中区间为既有实验输出，不是本次重新估计。
- 结尾三页约2分钟；全稿22页需按15分钟上限演练，参考文献只说明支撑关系。
'''
p=OUT/'开题汇报_完整内容稿.md'
s=p.read_text(); s=s[:s.index('## 第20页：')]+text
s=s.replace('下列20页','下列22页').replace('适合按约14–15分钟演练','按15分钟上限安排演练').replace('现有14页PDF尚未据此替换，视觉模板待用户选择。','已选用SimplePlus；完整LaTeX由build_slides.py生成。').replace('| 五、已有基础 | 20 | 一页简述，不展开成绩表 |','| 五、已有基础 | 20–22 | 三页图表：总体增量、分窗、流动性；约2分钟 |')
p.write_text(s)
(FIG/'sources.json').write_text(json.dumps({f:{'source':str(SRC/f),'sha256':hashlib.sha256((SRC/f).read_bytes()).hexdigest()} for f in ['group_ci.csv','window_score.csv']},ensure_ascii=False,indent=2))
# Replace only the existing closing section while the full manuscript awaits template selection.
p=OUT/'results_frames.tex'; s=''
s=s.replace('\\,/\\,14','\\,/\\,\\inserttotalframenumber')
def tab(headers,data):
    return '\\begin{tabular}{'+'l'*len(headers)+'}\\toprule\n'+' & '.join(headers)+r'\\\midrule'+'\n'+'\n'.join(' & '.join(r)+r'\\' for r in data)+'\n\\bottomrule\\end{tabular}\n'
def frame(title,img,table,claim,note):
    return '\\begin{frame}{'+title+'}\n\\begin{columns}[T]\n\\begin{column}{0.55\\textwidth}\n\\includegraphics[width=\\linewidth]{figures/'+img+'.pdf}\n\\end{column}\n\\begin{column}{0.44\\textwidth}\n\\fontsize{8}{11}\\selectfont\n'+'\\setlength{\\tabcolsep}{3pt}'+table+'\\par\\vspace{0.25cm}\n'+claim+'\n\\end{column}\\end{columns}\n\\sourcenote{'+note+'}\n\\end{frame}\n'
s+=''
data=[[label,f'{value(r):+.6f}',f"[{float(r['ci_low']):+.6f}, {float(r['ci_high']):+.6f}]"] for label,r in zip(['旧偏移','分位数偏移'],allrows)]
s+=frame('总体结果：市场增量对目标处理敏感','result_01_overall',tab(['方案','增量', '95\\%区间'],data),'已完成：五窗LSTM、训练期截尾、零目标补推断与偏移敏感性。\\par 两方案区间均跨零，尚不能认定市场历史具有稳定增益。','81股，1,081日，696,861个原始可观测目标（含883个补评零目标）。增量＝Universal减Augmented的原始目标分数，股票等权，正值更好。5日日期块，5,000次重采样。')
data=[]
for w in range(5):
    vals=[float(next(r for r in windows if int(r['window'])==w and r['comparison']==c)['stock_equal_improvement']) for c in [base,q]]
    data.append([str(w+1),*[f'{v:+.6f}' for v in vals]])
s+=frame('时间稳定性：增益方向随窗口变化','result_02_windows',tab(['窗口','旧偏移','分位数偏移'],data),'旧偏移3/5窗口为正；分位数偏移2/5窗口为正。\\par 合并均值不能代替跨时期稳定性证据。','与上一页使用同一完整评价资格；真实零目标使用有定义的原始目标分数。图表来自window\\_score.csv。')
data=[[g[0]+'组',f'{value(row(base,"liquidity_group",g)):+.6f}',f'{value(row(q,"liquidity_group",g)):+.6f}'] for g in groups]
s+=frame('流动性异质性：为后续检验提供方向','result_03_liquidity',tab(['池内组别','旧偏移','分位数偏移'],data),'高流动性组点估计较高，中低组更敏感。\\par 后续：冻结协议、共同性净化、历史池同架构对照与未接触时期验证。','固定81股内探索性分组；误差线为5日日期块95\\%区间。偏移设计发生在查看测试结果之后，不代表全A股或因果效应。来源：group\\_ci.csv。')
p.write_text(s)
print('Generated 3 figures, 3 tables; updated manuscript and existing deck closing section.')
