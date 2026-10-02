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
sources={'block.csv':R/'results_summary/next_block_top6.csv','daily.csv':R/'nextday_nonlinear/summary.csv','ablation.csv':R/'figure12_lstm_ablation/summary.csv','industry.json':R/'industry_lstm_30m/summary.json'}
for name,path in sources.items():shutil.copyfile(path,D/name)
(F/'main_sources.json').write_text(json.dumps({name:{'source':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()} for name,path in sources.items()},indent=2,ensure_ascii=False))
def csvread(n):return list(csv.DictReader((D/n).open()))
def plot(name,labels,vals,xlabel):
 fig,ax=plt.subplots(figsize=(6,3.7));ax.barh(range(len(vals)),vals,color='#045073',height=.55);ax.invert_yaxis();ax.set_yticks(range(len(vals)),labels,fontproperties=f,fontsize=11);ax.set_xlabel(xlabel,fontproperties=f,fontsize=11);ax.spines[['top','right','left']].set_visible(False);ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True);fig.tight_layout()
 for ext in ['pdf','png']:fig.savefig(F/f'{name}.{ext}',dpi=220,bbox_inches='tight')
 plt.close(fig)
def table(headers,rows):return '\\begin{tabular}{'+'l'*len(headers)+'}\\toprule\n'+' & '.join(headers)+r'\\\midrule'+'\n'+'\n'.join(' & '.join(r)+r'\\' for r in rows)+'\n\\bottomrule\\end{tabular}'
def frame(title,img,headers,rows,claim,note):
 return '\\begin{frame}{'+title+'}\n\\begin{columns}[T]\\begin{column}{0.54\\textwidth}\n\\includegraphics[width=\\linewidth]{figures/'+img+'.pdf}\n\\end{column}\\begin{column}{0.45\\textwidth}\\fontsize{8.5}{11.5}\\selectfont\\setlength{\\tabcolsep}{3pt}\n'+table(headers,rows)+'\\par\\medskip\n'+claim+'\n\\end{column}\\end{columns}\n\\sourcenote{'+note+'}\n\\end{frame}\n'
md='';tex=''
def markdown(title,img,heads,rows,claim):
 global md
 md+=f'## 第{21+md.count("## 第")}页：{title}\n\n![{title}](figures/{img}.png)\n\n'+'| '+' | '.join(heads)+' |\n|'+'---|'*len(heads)+'\n'+''.join('| '+' | '.join(row)+' |\n' for row in rows)+'\n'+claim+'\n\n'
block=[r for r in csvread('block.csv') if r['horizon_minutes']=='30']
labels=[r['candidate'].replace('_',' ').replace('augmented','A').replace('universal','U').upper() for r in block]; vals=[float(r['qlike']) for r in block]
plot('main_01_block',labels,vals,'股票等权QLIKE（越低越好）'); rows=[[l,f'{v:.6f}'] for l,v in zip(labels,vals)]
claim='冻结候选中LSTM A最低；U为跨股共享，A为额外加入市场历史。\\par LSTM的市场增量为0.209150减0.207424，约0.001726。'
note='下一30分钟任务：81股，696,314个共同预测键；原冻结标签/资格。U：Universal；A：Augmented。排名只对应已测试候选，不代表普遍显著胜出。'
tex+=frame('已有结果一：下一30分钟主模型比较','main_01_block',['模型/方案','QLIKE'],rows,claim,note);markdown('下一30分钟主模型比较','main_01_block',['模型/方案','QLIKE'],rows,claim.replace('\\par','')+' '+note)
daily=csvread('daily.csv');tasks=['daily2daily','intraday10m2daily','intraday30m2daily','intraday60m2daily']; labels=['日频','日内10分钟','日内30分钟','日内60分钟']
fig,ax=plt.subplots(figsize=(6,3.7)); rows=[]
for scheme,color in [('universal','#045073'),('augmented','#B56838')]:
 vals=[float(next(r for r in daily if r['task']==t and r['model']=='lstm' and r['scheme']==scheme)['stock_equal_qlike']) for t in tasks]
 ax.plot(range(4),vals,marker='o',color=color,label='LSTM '+scheme)
ax.set_xticks(range(4),labels,fontproperties=f);ax.set_ylabel('股票等权QLIKE（越低越好）',fontproperties=f);ax.legend(frameon=False,fontsize=9);ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.18);fig.tight_layout()
for ext in ['pdf','png']:fig.savefig(F/f'main_02_daily.{ext}',dpi=220,bbox_inches='tight')
plt.close(fig)
for t,l in zip(tasks,labels):rows.append([l,*[f"{float(next(r for r in daily if r['task']==t and r['model']=='lstm' and r['scheme']==c)['stock_equal_qlike']):.6f}" for c in ['universal','augmented']]])
claim='每日收盘后预测下一交易日全天RV。\\par 60分钟日内输入的LSTM A优于日频同方案；10分钟A略差。增益依赖频率与方案。'
note='81股、87,388个共同次日预测键；冻结协议。图中为LSTM同模型对照。完整非线性结果另含MLP/XGBoost共24项；显著性按配对检验分别报告。'
tex+=frame('已有结果二：日内信息能否改善次日预测','main_02_daily',['输入','LSTM U','LSTM A'],rows,claim,note);markdown('日内信息预测次日全天RV','main_02_daily',['输入','LSTM U','LSTM A'],rows,claim.replace('\\par','')+' '+note)
abl=csvread('ablation.csv');names=['drop_open60m','drop_close60m','drop_early_afternoon60m'];labels=['移除开盘','移除收盘','移除午后首段'];rs=[next(r for r in abl if r['variant']==n) for n in names];vals=[float(r['delta_qlike_vs_full']) for r in rs]
plot('main_03_ablation',labels,vals,'移除后QLIKE增加（越大表示该时段越重要）');rows=[[l,f'{float(r["stock_equal_qlike"]):.6f}',f'+{v:.6f}'] for l,r,v in zip(labels,rs,vals)]
claim='完整60分钟LSTM A：QLIKE=0.108330。\\par 移除开盘后重新训练，损失恶化最大；为A股日内时间结构提供证据。'
note='同一87,388个次日评价键。开盘与收盘移除的配对差之5日块95\\%区间：[0.004393, 0.008241]。结论限于该任务、架构与冻结协议；不推断市场机制因果。'
tex+=frame('已有结果三：开盘与收盘信息的预测价值','main_03_ablation',['重训消融','QLIKE','较完整模型'],rows,claim,note);markdown('开收盘时段重训消融','main_03_ablation',['重训消融','QLIKE','较完整模型'],rows,claim.replace('\\par','')+' '+note)
ind=json.loads((D/'industry.json').read_text());labels=['市场 LSTM','行业 LSTM','市场 OLS','行业 OLS'];vals=[r['stock_equal_qlike'] for r in ind];plot('main_04_industry',labels,vals,'股票等权QLIKE（越低越好）');rows=[[l,f'{v:.6f}'] for l,v in zip(labels,vals)]
claim='行业LSTM优于行业OLS；市场LSTM整体优于行业LSTM。\\par 当前同时改变训练池和输入，后续以固定池四通道对照识别行业净增量。'
note='69股、15个非单例行业、592,783个共同区间键；静态行业标签。股票等权QLIKE差为0.002073；DM时点平均差0.001878（p=0.0131）权重不同，不混作同一效应量。'
tex+=frame('已有结果四：行业池化与模型差异','main_04_industry',['完整方案','QLIKE'],rows,claim,note);markdown('行业池化与模型差异','main_04_industry',['完整方案','QLIKE'],rows,claim.replace('\\par','')+' '+note)
(P/'main_results_frames.tex').write_text(tex)
p=P/'开题汇报_完整内容稿.md';s=p.read_text();s=s.split('## 第21页：')[0];p.write_text(s+md)
print('Built four core-result slides with audited source snapshots.')
