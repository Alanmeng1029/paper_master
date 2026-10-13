"""Rebuild graphic answers from existing evidence. No fitting or new simulation.
Run --render-charts in the scientific Python environment to refresh figures.
"""
from pathlib import Path
import csv,json,re,hashlib,statistics,sys,os
P=Path(__file__).resolve().parent;ROOT=P.parents[1];F=P/'figures';D=F/'data'
def csvrows(path):return list(csv.DictReader(path.open()))
sources={}
# Released aggregate evidence is authoritative for this reviewed presentation.
RELEASE=ROOT/'docs/paper_results/releases/2026-10-13'
release_manifest=json.loads((RELEASE/'manifest.json').read_text())
for key, info in release_manifest.items():
 frozen=RELEASE/info['file']
 if hashlib.sha256(frozen.read_bytes()).hexdigest()!=info['sha256']:
  raise ValueError(f'Released evidence hash mismatch: {key}')
 sources[key]=frozen
F.mkdir(parents=True,exist_ok=True);D.mkdir(parents=True,exist_ok=True)
main={h:{r['candidate']:r for r in json.loads(sources[f'h{h}'].read_text())} for h in [10,30,60]}
monthly=csvrows(sources['monthly']);ms=csvrows(sources['monthly_summary']);slots=csvrows(sources['slots']);unseen=csvrows(sources['unseen']);daily=csvrows(sources['nextday']);abl=csvrows(sources['ablation'])
ind={h:{(r['model'],r['scheme']):r for r in csvrows(sources[f'industry{h}']) if r['task']==f'{h}m'} for h in [30,60]}
paired={30:[r for r in csvrows(sources['paired30']) if r['block_days']=='5'],60:[r for r in csvrows(sources['paired60']) if r['block_days']=='5']}
next69=[r for r in csvrows(sources['industry30']) if r['task']!='30m']
def pct(base,ext):return (base-ext)/base*100
models=['sarima','har','ols','lasso','xgboost','mlp','lstm']; schemes=['single','universal','augmented'];S={'single':'S','universal':'U','augmented':'A'}
def mainheat(kind,metric):
 names=['har','ols','lasso','xgboost','mlp','lstm'] if kind=='shared' else ['har','ols','xgboost','mlp','lstm'];a,b=('single','universal') if kind=='shared' else ('universal','augmented')
 return names,[[pct(float(main[h][f'{m}_{a}'][metric]),float(main[h][f'{m}_{b}'][metric])) if f'{m}_{a}' in main[h] and f'{m}_{b}' in main[h] else None for h in [10,30,60]] for m in names]

graphdata={}
if '--render-charts' in sys.argv:
 os.environ.setdefault('MPLCONFIGDIR','/tmp/proposal-matplotlib')
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.font_manager import FontProperties
 from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
 import numpy as np
 fontpath='/System/Library/Fonts/STHeiti Light.ttc';font=FontProperties(fname=fontpath);plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'font.size':12,'axes.labelsize':12,'xtick.labelsize':11,'ytick.labelsize':11,'pdf.fonttype':42,'figure.facecolor':'white'})
 colors={'single':'#8794A4','universal':'#156082','augmented':'#C57C36'}
 cmap=LinearSegmentedColormap.from_list('loss_improvement',['#C7854C','#FAFAF8','#1C617D']);cmap.set_bad('#ECEEF0')
 def clean(ax):
  ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.13);ax.set_axisbelow(True)
 def save(fig,name,data=None):
  if not getattr(fig,'_fixed_layout',False):fig.tight_layout()
  for ext in ['png','pdf']:fig.savefig(F/f'{name}.{ext}',dpi=260,bbox_inches='tight')
  plt.close(fig)
  if data is not None:graphdata[name]=data
 def colorlegend(fig,im,label):
  fig.subplots_adjust(left=.10,right=.82,bottom=.14,top=.88,wspace=.40)
  cax=fig.add_axes([.88,.17,.014,.67]);cb=fig.colorbar(im,cax=cax)
  cb.set_label(label,fontsize=11);cb.ax.tick_params(labelsize=10)
  fig._fixed_layout=True
 def heat(ax,arr,rows,cols,title,cap=30,labels=None):
  a=np.array([[np.nan if x is None else x for x in r] for r in arr],dtype=float)
  im=ax.imshow(a,cmap=cmap,norm=TwoSlopeNorm(vmin=-cap,vcenter=0,vmax=cap),aspect='auto')
  ax.set_xticks(range(len(cols)),cols);ax.set_yticks(range(len(rows)),rows);ax.set_title(title,pad=12,fontsize=14)
  for i in range(len(rows)):
   for j in range(len(cols)):
    val=a[i,j];txt=(labels[i][j] if labels is not None else ('无S方案' if rows[i] in ['MLP','LSTM'] and np.isnan(a[i]).all() else '无对照')) if np.isnan(val) else (labels[i][j] if labels is not None else f'{val:+.2f}%')
    ax.text(j,i,txt,ha='center',va='center',fontsize=11,color='white' if not np.isnan(val) and abs(val)>cap*.6 else '#172938')
  for spine in ax.spines.values():spine.set_visible(False)
  ax.tick_params(length=0);return im
 # M1: one temporal chart and one frequency summary, avoiding mixed regression groups.
 fig,axes=plt.subplots(1,2,figsize=(13,4.7),gridspec_kw={'width_ratios':[1.75,1]})
 freq=['daily','10m','30m','60m'];cl=['#A1A9B3','#57A1BC','#176387','#C17A38'];lab=['日频','10分钟','30分钟','60分钟']
 for k,c,l in zip(freq,cl,lab):
  rows=sorted([r for r in monthly if r['frequency']==k],key=lambda r:r['period']);axes[0].plot(range(len(rows)),[float(r['stock_equal_adjusted_r_squared']) for r in rows],color=c,lw=1.65,label=l)
 ticks=[0,24,48,72,103];axes[0].set_xticks(ticks,[rows[t]['period'][:7] for t in ticks],rotation=20);axes[0].set_ylim(0,.85);axes[0].set_ylabel('月度股票等权调整R²');axes[0].legend(ncol=4,frameon=False,fontsize=11,loc='upper left');clean(axes[0])
 vals=[float(next(r for r in ms if r['frequency']==k)['mean_monthly_stock_equal_adjusted_r_squared']) for k in freq];std=[float(next(r for r in ms if r['frequency']==k)['std_over_months']) for k in freq]
 y=np.arange(4);axes[1].barh(y,vals,color=cl,height=.55);axes[1].set_yticks(y,lab);axes[1].invert_yaxis();axes[1].set_xlim(0,.66);axes[1].set_xlabel('104个月的平均调整R²')
 for i,(v,s) in enumerate(zip(vals,std)):axes[1].text(v+.015,i,f'{v:.3f}\n月度标准差 {s:.3f}',va='center',fontsize=10)
 clean(axes[1]);save(fig,'g_M1_monthly',{'mean':vals,'monthly_std':std})
 fig,axes=plt.subplots(1,3,figsize=(13,4.4),sharey=True)
 for ax,h,c in zip(axes,[10,30,60],cl[1:]):
  rs=sorted([r for r in slots if int(r['horizon_minutes'])==h and r['sample']=='complete_observation'],key=lambda r:int(r['slot']));x=[h*(int(r['slot'])+.5) for r in rs];v=[float(r['mean_adjusted_r_squared']) for r in rs]
  ax.axvspan(120,240,color='#EAEFF2',alpha=.55);ax.axvline(120,color='#A2ABB4',ls='--',lw=1);ax.plot(x,v,color=c,lw=2,marker='o',ms=4);ax.scatter(x[-1],v[-1],s=45,color='#C57C36',zorder=4)
  ax.set_title(f'{h}分钟区间',fontsize=15);ax.set_xlim(0,240);ax.set_ylim(.08,.28);ax.set_xticks([0,60,120,180,240]);ax.set_xlabel('累计交易分钟');ax.text(58,.272,'上午',ha='center',fontsize=11);ax.text(180,.272,'午后',ha='center',fontsize=11);clean(ax)
 axes[0].set_ylabel('分交易格的股票等权调整R²');save(fig,'g_M1_slots')
 # M2: all 16 candidates, not only hand-picked S/U/A contrasts.
 fig,axes=plt.subplots(1,2,figsize=(13,5.2),sharey=True)
 for ax,metric in zip(axes,['qlike','log_mse']):
  for k,off in zip(schemes,[-.17,0,.17]):
   xs=[];ys=[]
   for i,m in enumerate(models):
    name=f'{m}_{k}'
    if name in main[30]:xs.append(float(main[30][name][metric]));ys.append(i+off)
   ax.scatter(xs,ys,c=colors[k],s=47,label=S[k],edgecolors='white',linewidth=.4)
  ax.set_yticks(range(7),[m.upper() for m in models]);ax.invert_yaxis();ax.set_xlabel(('QLIKE（对数坐标）' if metric=='qlike' else 'log-MSE')+'，越低越好');clean(ax)
  if metric=='qlike':ax.set_xscale('log');ax.set_xticks([.2,.3,.5,1,3,7]);ax.set_xticklabels(['0.2','0.3','0.5','1','3','7'])
  ax.legend(title='训练/输入方案',ncol=3,frameon=False,fontsize=11)
 save(fig,'g_M2_models30',{n:{m:r[m] for m in ['qlike','log_mse']} for n,r in main[30].items()})
 for kind in ['shared','market']:
  fig,axes=plt.subplots(1,2,figsize=(13,4.6));arrs={}
  for ax,metric in zip(axes,['qlike','log_mse']):
   names,a=mainheat(kind,metric);im=heat(ax,a,[m.upper() for m in names],['10分钟','30分钟','60分钟'],'QLIKE' if metric=='qlike' else 'log-MSE');arrs[metric]=a
  colorlegend(fig,im,'相对损失下降（%；正值更好）');save(fig,f'g_M2_{kind}',arrs)
 # Median summaries avoid one stock dominating transfer averages.
 ums=['ols_unseen','ols_universal','ols_augmented','lasso_universal','mlp_universal','mlp_augmented','lstm_universal','lstm_augmented'];ul=['单股OLS','OLS U','OLS A','LASSO U','MLP U','MLP A','LSTM U','LSTM A']
 fig,axes=plt.subplots(1,2,figsize=(13,4.9),sharey=True)
 for ax,metric in zip(axes,['qlike','log_mse']):
  v=[statistics.median(float(r[metric]) for r in unseen if r['preprocessing']=='causal_heldout' and r['model']==m) for m in ums];ax.scatter(v,range(len(v)),s=62,color='#176387');ax.set_yticks(range(8),ul);ax.invert_yaxis();ax.set_xlabel('逐股中位QLIKE' if metric=='qlike' else '逐股中位log-MSE');clean(ax)
 save(fig,'g_M2_unseen')
 # M3: resolution and model coverage separated from time-slot removal.
 tasks=['daily2daily','intraday10m2daily','intraday30m2daily','intraday60m2daily'];tl=['日频','日内10分钟','日内30分钟','日内60分钟']
 fig,axes=plt.subplots(1,2,figsize=(13,4.4))
 for ax,metric in zip(axes,['stock_equal_qlike','stock_equal_log_mse']):
  for k in ['universal','augmented']:
   v=[float(next(r for r in daily if r['task']==t and r['model']=='lstm' and r['scheme']==k)[metric]) for t in tasks];ax.plot(range(4),v,color=colors[k],lw=2,marker='o',label=f'LSTM {S[k]}')
  ax.set_xticks(range(4),tl);ax.set_ylabel('QLIKE' if 'qlike' in metric else 'log-MSE');ax.legend(frameon=False);clean(ax)
 save(fig,'g_M3_resolution')
 fig,axes=plt.subplots(1,2,figsize=(13,4.7));rowspec=[(m,k) for m in ['xgboost','mlp','lstm'] for k in ['universal','augmented']]
 for ax,metric in zip(axes,['stock_equal_qlike','stock_equal_log_mse']):
  a=[]
  for m,k in rowspec:
   base=float(next(r for r in daily if r['task']=='daily2daily' and r['model']==m and r['scheme']==k)[metric]);a.append([pct(base,float(next(r for r in daily if r['task']==t and r['model']==m and r['scheme']==k)[metric])) for t in tasks[1:]])
  im=heat(ax,a,[f'{m.upper()} {S[k]}' for m,k in rowspec],tl[1:],'QLIKE' if 'qlike' in metric else 'log-MSE',cap=20)
 colorlegend(fig,im,'相对日频的损失下降（%）');save(fig,'g_M3_models')
 fig,axes=plt.subplots(1,2,figsize=(13,4.1));ars=[next(r for r in abl if r['variant']==k) for k in ['drop_open60m','drop_early_afternoon60m','drop_close60m']]
 for ax,metric in zip(axes,['delta_qlike_vs_full','delta_log_mse_vs_full']):
  v=[float(r[metric]) for r in ars];ax.barh(range(3),v,color=['#C57C36','#5E8FA5','#A5B5C0'],height=.55);ax.set_yticks(range(3),['移除开盘首格','移除午后首格','移除收盘末格']);ax.invert_yaxis();ax.set_xlim(0,max(v)*1.22);ax.set_xlabel(('QLIKE' if 'qlike' in metric else 'log-MSE')+'损失增加，越大说明移除影响越大')
  for i,x in enumerate(v):ax.text(x+max(v)*.025,i,f'+{x:.5f}',va='center',fontsize=11)
  clean(ax)
 save(fig,'g_M3_ablation')
 # N1: same-pool evidence, both horizons and both losses.
 specs=[(30,'ols'),(60,'ols'),(30,'lstm'),(60,'lstm')];labels=['OLS 30分钟','OLS 60分钟','LSTM 30分钟','LSTM 60分钟']
 fig,axes=plt.subplots(1,2,figsize=(13,4.5),sharey=True)
 for ax,metric in zip(axes,['qlike','log_mse']):
  for i,(h,m) in enumerate(specs):
   base=float(ind[h][(m,'B')][metric]);ext=float(ind[h][(m,'D')][metric]);v=pct(base,ext);ax.scatter(v,i,s=65,color='#176387' if m=='ols' else '#C57C36')
   if metric=='qlike':
    rr=next(r for r in paired[h] if r['comparison']==f'{h}m_{m}_B_D_s42' and (h==30 or r['metric']=='qlike'));lo=float(rr['ci_low'])/base*100;hi=float(rr['ci_high'])/base*100;ax.hlines(i,lo,hi,color='#176387' if m=='ols' else '#C57C36',lw=1.5)
   ax.annotate(f'{v:+.2f}%',(v,i),xytext=(0,9),textcoords='offset points',ha='center',fontsize=11)
  ax.axvline(0,color='#9BA4AA',lw=1);ax.set_yticks(range(4),labels);ax.invert_yaxis();ax.set_ylim(3.6,-.6);ax.set_xlabel('加入行业后的相对损失下降（%）');ax.set_title('QLIKE及95%日期块区间' if metric=='qlike' else 'log-MSE点估计',fontsize=14);clean(ax)
 save(fig,'g_N1_increment')
 fig,axes=plt.subplots(1,2,figsize=(13,4.0));cons=[('B','D','行业D对B'),('B','E','重复市场E对B'),('E','D','行业D对等宽E')]
 for ax,metric in zip(axes,['qlike','log_mse']):
  a=[[pct(float(ind[h][('lstm',b)][metric]),float(ind[h][('lstm',e)][metric])) for h in [30,60]] for b,e,l in cons];im=heat(ax,a,[l for b,e,l in cons],['30分钟','60分钟'],'QLIKE' if metric=='qlike' else 'log-MSE',cap=1.1)
 colorlegend(fig,im,'相对损失下降（%）');save(fig,'g_N1_E')
 fig,axes=plt.subplots(1,2,figsize=(13,4.2));ss=['A','B','C','D','E']
 for ax,metric in zip(axes,['qlike','log_mse']):
  a=[];lbl=[]
  for h,m in specs:
   base=float(ind[h][(m,'B')][metric]);vals=[float(ind[h][(m,k)][metric]) if (m,k) in ind[h] else None for k in ss];a.append([None if v is None else pct(base,v) for v in vals]);lbl.append(['不设E' if v is None else f'{v:.6f}' for v in vals])
  heat(ax,a,labels,ss,('QLIKE' if metric=='qlike' else 'log-MSE')+'完整输入结果',cap=25,labels=lbl)
 save(fig,'g_N1_full')
 fig,axes=plt.subplots(1,2,figsize=(13,4.4));cs=[('daily2daily','B','daily2daily','D','日频：加行业'),('intraday60m2daily','B','intraday60m2daily','D','日内：加行业'),('daily2daily','B','intraday60m2daily','B','B：日频改日内'),('daily2daily','D','intraday60m2daily','D','D：日频改日内')]
 def nval(t,k,metric):return float(next(r for r in next69 if r['task']==t and r['scheme']==k)[metric])
 for ax,metric in zip(axes,['qlike','log_mse']):
  v=[pct(nval(t,k,metric),nval(t2,k2,metric)) for t,k,t2,k2,l in cs];ax.scatter(v,range(4),s=70,color=['#A5B5C0','#A5B5C0','#176387','#176387']);ax.axvline(0,color='#9BA4AA',lw=1);ax.set_yticks(range(4),[l for *_,l in cs]);ax.invert_yaxis();ax.set_ylim(3.6,-.6);ax.set_xlabel(('QLIKE' if metric=='qlike' else 'log-MSE')+'相对损失下降（%）');clean(ax)
  for i,x in enumerate(v):ax.annotate(f'{x:+.2f}%',(x,i),xytext=(0,9),textcoords='offset points',ha='center',fontsize=11)
 save(fig,'g_N1_nextday')
 (D/'graphic_plot_values.json').write_text(json.dumps(graphdata,ensure_ascii=False,indent=2))

frames=[];md=[]
def plain(text):
 return re.sub(r'\\textbf\{([^{}]*)\}',r'\1',text).replace('\\par','\n').replace('\\medskip','').replace('\\%','%')
def add(title,body,note='',image=None):
 n=20+len(frames)
 body=re.sub(r'(?<!\\)%',r'\\%',body);note=re.sub(r'(?<!\\)%',r'\\%',note)
 if image:
  tex=r'\centering\includegraphics[width=\textwidth,height=4.75cm,keepaspectratio]{figures/'+image+r'.png}\par\smallskip\raggedright\small '+body
  markdown=f'![{title}](figures/{image}.png)\n\n'+plain(body)
 else:tex=r'\small '+body;markdown=plain(body)
 frames.append(r'\begin{frame}{'+title+'}\n'+r'\setlength{\parskip}{0.25em}\renewcommand{\arraystretch}{1.1}'+tex+'\n'+r'\sourcenote{'+note+'}\n'+r'\end{frame}'+'\n');md.append(f'## 第{n}页：{title}\n\n{markdown}\n\n{note.replace(chr(92)+"%","%")}\n\n')
add('M1：日内共同性更强，月度变化更稳定',r'\textbf{原论文结论得到方向支持}：三个日内期限的月度平均共同性均高于日频，月度标准差约0.068—0.070，低于日频0.150。','81股、同104个月；月度逐股同期回归，再跨股等权。平均调整R²分别为日频0.243、10/30/60分钟0.448/0.519/0.529。描述性共同性不是预测准确率。','g_M1_monthly')
add('M1：A股未呈现原论文的收盘共同性峰值',r'\textbf{日内位置模式存在差异}：末格在10/30/60分钟分别排名24/24、8/8、3/4。开盘、午后与收盘的相对形态不同，不预设A股共同性始终高于美股。','横轴为交易区间中心的累计交易分钟，虚线为上午与午后的分界，不计午休长度。三图统一纵轴尺度；逐股、逐交易格跨日期回归，股票等权。不同区间长度的分组分别解释。','g_M1_slots')
add('M2：LSTM模型族领先，最优方案随指标变化',r'\textbf{神经网络优势得到候选集内支持}：10分钟QLIKE/log-MSE最优分别为LSTM U/A，30分钟为LSTM A/U，60分钟均为LSTM A。模型族排名与S/U/A增量是两个问题。','图示30分钟全部16项候选，QLIKE采用对数横轴以保留LASSO极端值；两损失均越低越好。原文MLP/LSTM仅做U/A，A股沿用此范围；10分钟候选不含XGBoost。排名本身不证明交互机制或普遍显著性。','g_M2_models30')
# Full table is an ordinary results page, not a backup.
legacy=(P/'main_results_frames.tex').read_text();old=re.findall(r'\\begin\{frame\}.*?\\end\{frame\}',legacy,re.S)[0]
frames.append(old.replace('已有结果一：下一30分钟完整模型结果','M2：30分钟完整候选结果与实现效用')+'\n')
n=20+len(frames)-1;full=(P/'complete_model_table.md').read_text();md.append(f'## 第{n}页：M2：30分钟完整候选结果与实现效用\n'+full)
add('M2：共享训练的收益依模型、期限与指标',r'\textbf{U对S回答参数共享问题}：OLS/HAR在30/60分钟的QLIKE不改善，10分钟改善；其他模型与log-MSE需分别判断。LASSO的大幅改善伴随单股方案的极端QLIKE，不据此推出统一共享机制。','原论文因计算资源限制仅设置MLP/LSTM的U与A，A股沿用此范围，灰格标记无S方案，无法据此判断其共享收益。正值为相对损失下降，色彩在±30%饱和；10分钟XGBoost无对照。','g_M2_shared')
add('M2：线性市场增广结论保留，非线性收益有边界',r'\textbf{A对U回答市场输入问题}：OLS/HAR三个期限的两损失均改善。MLP与XGBoost现有增广对照的两指标均未改善，LSTM方向随指标与期限变化，原文“多数模型受益”的综合结论在A股只得到条件性支持。','股票等权、期限内共同样本；正值表示市场增广降低损失。色彩在±30%饱和，灰格为无可用对照。均值方向与统计显著性分别解释，不以不同期限绝对损失判断最优频率。','g_M2_market')
add('M2：训练未见股票中的序列模型泛化例证',r'\textbf{固定参数后仍有模型差异}：16股60分钟比较中，LSTM与MLP的逐股中位损失较低。LSTM A的QLIKE中位数0.156930，单股OLS为0.213697；此为特定设定的泛化证据。','16只2021年上市股票不参与主模型估计，使用自身既有历史与窗前自身预处理；权重、归一化和81股市场固定。单股OLS训练设定不同，差距不能归因于参数共享；中位数与均值口径不混用。','g_M2_unseen')
add('M3：日内历史改善次日预测，但分辨率并非越细越好',r'\textbf{同一LSTM的双指标比较}：60分钟日内输入的QLIKE较低，30分钟U的log-MSE最低。10分钟A相对日频的QLIKE略差、log-MSE较好，最优输入需按指标说明。','81股、87,388个股票与日期共同观测；目标均为下一交易日全天RV，仅改变历史输入。U为共享训练，A另加市场。图中是描述性均值，不将所有差异称为显著改善。','g_M3_resolution')
add('M3：日内至次日的收益具有跨模型差异',r'\textbf{原论文的次日扩展得到部分支持}：LSTM较稳定，MLP与XGBoost的收益依分辨率和指标变化。原论文更广泛的日内优势，不能由单一LSTM结果代替全部模型验证。','24项非线性结果含6项日频基准，形成图中18项同模型同方案的日内对日频比较。正值更好；两图分别评价QLIKE和log-MSE。传统线性次日规格亦缺乏一致日内收益，其尾部误差单独解释。','g_M3_models')
add('M3：移除开盘首格的预测损失增加更大',r'\textbf{两个指标均显示开盘首格影响更大}：移除开盘、午后首格、收盘末格后重训，次日全天目标保持不变。该LSTM结果与原文收盘重要性的方向不同。',r'81股、同87,388个次日观测；移除当日第1/3/4个60分钟格的自身与市场输入。原文收盘重要性来自OLS系数，本页为LSTM重训消融，两者不能作为同方法严格否证。开盘减收盘损失的QLIKE日期块95\%区间为[0.004393,0.008241]。','g_M3_ablation')
add('N1：行业消融的评价范围与E对照',r'''\textbf{模型范围}：固定69股的30/60分钟行业输入对照覆盖OLS与LSTM，分别代表透明线性基准与序列模型。HAR、LASSO、MLP和XGBoost的原框架结果已展示，但不构成这些模型的同池行业增量证据。\par\medskip
\textbf{三个关键输入}：\par
$B=[\text{个股历史},\ \text{市场历史}]$\par
$D=[\text{个股历史},\ \text{市场历史},\ \text{行业历史}]$\par
$E=[\text{个股历史},\ \text{市场历史},\ \text{重复市场历史}]$\par\medskip
\textbf{为什么重复市场？}：B为两通道，D和E均为三通道。E的第三通道是已有市场的复制，不增加独立信息，却改变输入维度与输入层参数化。若E也改善B，新增通道的收益就不能全部归于行业信息；D对E在同宽下辅助评价行业来源。''','69股共享训练、固定81股市场，行业均值排除自身。E仅用于LSTM；同宽不等于优化路径相同。E是辅助诊断，不能单独证明容量收益或行业无效。')
add('N1：OLS行业增量跨30/60分钟保持，LSTM指标不一致',r'\textbf{双指标回答}：OLS的QLIKE改善约1.34\%/1.45\%，log-MSE也改善。LSTM在30分钟呈QLIKE略差、log-MSE略好，60分钟两者均略差，尚无一致行业收益。',r'固定69股、各期限内部B与D比较。QLIKE线段为5日同步日期块95\%区间；log-MSE图报告点估计，不据此宣称显著性。OLS QLIKE主比较Holm p为0.006/0.0044。30/60分钟LSTM序列布局不同，不解释为纯期限因果。','g_N1_increment')
add('N1：等宽E对照的表现随指标与期限变化',r'\textbf{E并非普遍最优}：30分钟E的QLIKE优于D，但log-MSE较差；60分钟E的log-MSE较好，QLIKE仍不及B。通道宽度或优化变化可以影响结果，不应全部归功于行业信息。','同69股LSTM：D对B为(B−D)/B，E对B为(B−E)/B，D对E为(E−D)/E。30分钟D对E的QLIKE差异较明确，60分钟区间跨0；单次初始化下，E不能单独识别容量或优化机制。','g_N1_E')
add('N1：固定训练池的完整输入比较',r'\textbf{完整结果保留}：A为自身，B为自身与市场，C为自身与行业，D为三者，E重复市场。LSTM的绝对损失较低与行业边际收益不稳定可以同时成立。','全部18项30/60分钟同池输入方案，两损失的实际值直接标注。颜色表示相对各行B基准的改善，仅在同模型同期限行内解释；OLS不设置E，灰格不是零损失。30/60分钟目标不同，不能据跨行绝对值宣布最优期限。','g_N1_full')
add('M3与N1交叉：次日收益主要来自日内输入',r'\textbf{同标签分别评价两种增量}：69股LSTM的日内历史相对日频，在B/D下QLIKE下降约2.30\%/2.47\%，log-MSE也下降；新增行业输入本身没有一致次日增益。','74,428个共同次日观测。B=自身与市场，D另加行业；四项比较单独Holm校正，两个分辨率QLIKE p为0.035/0.046。行业QLIKE区间跨0；log-MSE仅描述点估计。此69股结果与81股结果分开评价。','g_N1_nextday')
add('原论文结论的A股支持程度与本文研究落点',r'''\textbf{方向支持}：日内共同性更强、月度变化更稳定；已评价候选中LSTM模型族领先，并提供训练未见股票的泛化例证。\par\medskip
\textbf{条件性支持}：线性模型的市场增广收益保留。共享训练、非线性增广与日内至次日收益依模型、期限和损失指标而异，不概括为所有模型普遍受益。\par\medskip
\textbf{时段差异}：未呈现原文收盘共同性峰值；A股LSTM开盘移除影响更大，但与原文OLS系数的重要性测量分别解释。\par\medskip
\textbf{本文新增证据}：固定同池行业信息补充OLS，在LSTM中尚无一致收益。该差异引出N2对位置加权、信息门控与图关系表示的适配假设，既有结果不证明这些候选结构有效。''','原论文依据：Zhang等（2024）共同性、预测比较与结论章节。A股证据受回顾性样本、全样本截尾、已分析历史测试和单次初始化限制；模型排名不等于已识别因果机制。')
src=(P/'开题汇报_完整内容稿.md').read_text();(P/'question_results_frames.tex').write_text('\n'.join(frames));(P/'开题汇报_完整内容稿.md').write_text(src.split('## 第20页：',1)[0]+''.join(md))
(D/'question_result_sources.json').write_text(json.dumps({n:{'path':str(p.resolve()),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for n,p in sources.items()},ensure_ascii=False,indent=2))
print(f'Built {len(frames)} results pages; total {19+len(frames)} pages, all in the main presentation.')
