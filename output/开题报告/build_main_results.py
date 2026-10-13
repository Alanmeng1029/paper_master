"""Build proposal result slides from frozen original-task summaries, not audit deltas."""
from pathlib import Path
import csv,json,hashlib,os,shutil
os.environ.setdefault('MPLCONFIGDIR','/tmp/proposal-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
P=Path(__file__).resolve().parent;R=P.parents[1]/'artifacts/research_v3_author/reports_current'; F=P/'figures'; D=F/'data';D.mkdir(exist_ok=True)
f=FontProperties(fname='/System/Library/Fonts/STHeiti Light.ttc')
sources={'block.csv':R/'results_summary/next_block_top6.csv','block_full.json':R/'horizon=30/summary.json','daily.csv':R/'nextday_nonlinear/summary.csv','ablation.csv':R/'figure12_lstm_ablation/summary.csv','industry.json':R/'industry_lstm_30m/summary.json'}
for name,path in sources.items():shutil.copyfile(path,D/name)
(F/'main_sources.json').write_text(json.dumps({name:{'source':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()} for name,path in sources.items()},indent=2,ensure_ascii=False))
def csvread(n):return list(csv.DictReader((D/n).open()))
def plot(name,labels,vals,xlabel):
 fig,ax=plt.subplots(figsize=(6,3.7));ax.barh(range(len(vals)),vals,color='#045073',height=.55);ax.invert_yaxis();ax.set_yticks(range(len(vals)),labels,fontproperties=f,fontsize=11);ax.set_xlabel(xlabel,fontproperties=f,fontsize=11);ax.spines[['top','right','left']].set_visible(False);ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True);fig.tight_layout()
 for ext in ['pdf','png']:fig.savefig(F/f'{name}.{ext}',dpi=220,bbox_inches='tight')
 plt.close(fig)
def table(headers,rows,spec=None):return '\\begin{tabular}{'+(spec or 'l'*len(headers))+'}\\toprule\n'+' & '.join(headers)+r'\\\midrule'+'\n'+'\n'.join(' & '.join(r)+r'\\' for r in rows)+'\n\\bottomrule\\end{tabular}'
def frame(title,img,headers,rows,claim,note):
 return '\\begin{frame}{'+title+'}\n\\begin{columns}[T]\\begin{column}{0.54\\textwidth}\n\\includegraphics[width=\\linewidth]{figures/'+img+'.pdf}\n\\end{column}\\begin{column}{0.45\\textwidth}\\fontsize{8.5}{11.5}\\selectfont\\setlength{\\tabcolsep}{3pt}\n'+table(headers,rows)+'\\par\\medskip\n'+claim+'\n\\end{column}\\end{columns}\n\\sourcenote{'+note+'}\n\\end{frame}\n'
md='';tex=''
def markdown(title,img,heads,rows,claim):
 global md
 md+=f'## 第{21+md.count("## 第")}页：{title}\n\n![{title}](figures/{img}.png)\n\n'+'| '+' | '.join(heads)+' |\n|'+'---|'*len(heads)+'\n'+''.join('| '+' | '.join(row)+' |\n' for row in rows)+'\n'+claim+'\n\n'
block=json.loads((D/'block_full.json').read_text())
assert len(block)==16 and all(r['n']==696314 and r['symbols']==81 for r in block)
order=['sarima','har','ols','lasso','xgboost','mlp','lstm']
block=sorted(block,key=lambda r:(order.index(r['candidate'].rsplit('_',1)[0]),['single','universal','augmented'].index(r['candidate'].rsplit('_',1)[1])))
rows=[]
for r in block:
 model,scheme=r['candidate'].rsplit('_',1)
 rows.append([model.upper(),{'single':'S','universal':'U','augmented':'A'}[scheme],f"{r['qlike']:.6f}",f"{r['log_mse']:.6f}",f"{r['ru_percent']:.6f}"])
with (D/'block_full.csv').open('w') as stream:
 writer=csv.writer(stream);writer.writerow(['model','scheme','stock_equal_qlike','stock_equal_log_mse','ru_percent']);writer.writerows(rows)
heads=['模型','方案','QLIKE $\\downarrow$','log-MSE $\\downarrow$','RU (\\%) $\\uparrow$']
claim='30分钟样本中，LSTM增广模型的QLIKE最低。OLS增广后由0.372903降至0.299948，MLP与XGBoost未呈现同方向改善。'
note='81股、696,314个共同预测观测。S=单股，U=共享，A=共享加市场。MLP/LSTM仅列U/A，不据此判断U对S收益。QLIKE对严重低估敏感，LASSO S不宜仅凭log-MSE判断。RU为无成本效用，非策略收益率。'
latex_rows=[r[:] for r in rows]
for r in latex_rows:
 if r[0]=='LSTM':
  for col in ([2,4] if r[1]=='A' else [3]):r[col]=r'\textbf{'+r[col]+'}'
tex+='\\begin{frame}{已有结果一：下一30分钟完整模型结果}\n\\centering\\fontsize{8}{8.9}\\selectfont\\renewcommand{\\arraystretch}{0.94}\\setlength{\\tabcolsep}{9pt}\n'+table(heads,latex_rows,'llrrr')+'\\par\\smallskip\\raggedright\\fontsize{8}{10}\\selectfont '+claim+'\n\\sourcenote{'+note+'}\n\\end{frame}\n'
markdown('下一30分钟完整模型结果（三线表）','main_01_block', ['模型','方案','QLIKE ↓','log-MSE ↓','无成本RU (%) ↑'],rows,claim+' '+note)
# The full table replaces the selected-model chart on this slide.
md=md.replace('![下一30分钟完整模型结果（三线表）](figures/main_01_block.png)\n\n','')
daily=csvread('daily.csv');tasks=['daily2daily','intraday10m2daily','intraday30m2daily','intraday60m2daily']; labels=['日频','日内10分钟','日内30分钟','日内60分钟']
fig,ax=plt.subplots(figsize=(6,3.7)); rows=[]
for scheme,color in [('universal','#045073'),('augmented','#B56838')]:
 vals=[float(next(r for r in daily if r['task']==t and r['model']=='lstm' and r['scheme']==scheme)['stock_equal_qlike']) for t in tasks]
 ax.plot(range(4),vals,marker='o',color=color,label='LSTM '+scheme)
ax.set_xticks(range(4),labels,fontproperties=f);ax.set_ylabel('股票等权QLIKE（越低越好）',fontproperties=f);ax.legend(frameon=False,fontsize=9);ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.18);fig.tight_layout()
for ext in ['pdf','png']:fig.savefig(F/f'main_02_daily.{ext}',dpi=220,bbox_inches='tight')
plt.close(fig)
for t,l in zip(tasks,labels):rows.append([l,*[f"{float(next(r for r in daily if r['task']==t and r['model']=='lstm' and r['scheme']==c)['stock_equal_qlike']):.6f}" for c in ['universal','augmented']]])
claim='表中均为QLIKE，越低越好。U为共享训练，A另加市场历史。\\par 各方案预测同一次日全天RV，只改变历史输入分辨率。60分钟输入平均损失较低，10分钟增广方案略差，方向依赖输入方案。'
note='每日收盘后预测下一交易日全天RV；81股、87,388个股票与日期预测观测。表中为同模型、同目标的描述性比较，均值排序不代表普遍显著优势。'
tex+=frame('次日扩展：历史输入分辨率与预测表现','main_02_daily',['输入','LSTM U','LSTM A'],rows,claim,note);markdown('日内信息预测次日全天RV','main_02_daily',['输入','LSTM U','LSTM A'],rows,claim.replace('\\par','')+' '+note)
abl=csvread('ablation.csv');names=['drop_open60m','drop_close60m','drop_early_afternoon60m'];labels=['移除开盘','移除收盘','移除午后首段'];rs=[next(r for r in abl if r['variant']==n) for n in names];vals=[float(r['delta_qlike_vs_full']) for r in rs]
plot('main_03_ablation',labels,vals,'移除后QLIKE增加（越大表示该时段越重要）');rows=[[l,f'{float(r["stock_equal_qlike"]):.6f}',f'+{v:.6f}'] for l,r,v in zip(labels,rs,vals)]
claim='完整LSTM增广模型：QLIKE=0.108330。\\par 移除当日对应60分钟输入后重新训练，次日全天目标保持不变。开盘首段移除后的损失增幅最大。'
note='81股、87,388个共同次日预测观测。开盘、午后首段、收盘分别指当日第1、第3、第4个60分钟交易格，自身与市场通道同时移除。“开盘移除损失减收盘移除损失”的95\\%日期块区间为[0.004393, 0.008241]。结论限于该任务与模型。'
tex+=frame('次日扩展：移除时段输入的预测比较','main_03_ablation',['重训消融','QLIKE','较完整模型'],rows,claim,note);markdown('开收盘时段重训消融','main_03_ablation',['重训消融','QLIKE','较完整模型'],rows,claim.replace('\\par','')+' '+note)
ind=json.loads((D/'industry.json').read_text());labels=['市场 LSTM','行业 LSTM','市场 OLS','行业 OLS'];vals=[r['stock_equal_qlike'] for r in ind];plot('main_04_industry',labels,vals,'股票等权QLIKE（越低越好）');rows=[[l,f'{v:.6f}'] for l,v in zip(labels,vals)]
claim='行业LSTM优于行业OLS；市场LSTM整体优于行业LSTM。\\par 当前同时改变训练池和输入，后续以固定池四通道对照识别行业净增量。'
note='69股、15个非单例行业、592,783个共同区间键；静态行业标签。股票等权QLIKE差为0.002073；DM时点平均差0.001878（p=0.0131）权重不同，不混作同一效应量。'
tex+=frame('已有结果四：行业池化与模型差异','main_04_industry',['完整方案','QLIKE'],rows,claim,note);markdown('行业池化与模型差异','main_04_industry',['完整方案','QLIKE'],rows,claim.replace('\\par','')+' '+note)
(P/'main_results_frames.tex').write_text(tex)
p=P/'开题汇报_完整内容稿.md';s=p.read_text();s=s.split('## 第21页：')[0];p.write_text(s+md)
print('Built four core-result slides with audited source snapshots.')

# Keep the validated new industry/nextday slides when refreshing old snapshots.
core_validation=P.parents[1]/'output/行业核心实验/全量结果/validation.json'
if core_validation.exists():
 import subprocess
 task_python=P.parents[1]/'.venv-research/bin/python'
 subprocess.run([str(task_python),str(P.parents[1]/'scripts/integrate_industry_core.py')],
                cwd=P.parents[1],env={**os.environ,'PYTHONPATH':str(P.parents[1]/'src')},check=True)
