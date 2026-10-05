"""Update embedded empirical tables/plots in the editable standalone thesis."""
from __future__ import annotations
import csv
import json
import re
from pathlib import Path
import numpy as np
import polars as pl
from intraday_volatility.industry_core import digest
from intraday_volatility.io import atomic_json

P = Path(__file__).resolve().parent.parent
OUT = P / 'output/论文初稿'
REPORT = P / 'output/行业核心实验/现有预测稳健性复核'
ROOT = P / 'artifacts/research_v3_author'
OLD = ROOT / 'reports_current'
CORE = ROOT / 'industry_core_frozen_v1'
SOURCES = {}


def readcsv(path):
    SOURCES[str(path)] = digest(path)
    return list(csv.DictReader(path.open()))


def readjson(path):
    SOURCES[str(path)] = digest(path)
    return json.loads(path.read_text())


def tex(s):
    return str(s).replace('&', r'\&').replace('%', r'\%').replace('_', r'\_').replace('−', '$-$')


def f(x, d=6):
    x = float(x)
    if abs(x) >= 1e5:
        mant, exponent = f'{x:.3e}'.split('e')
        return rf'${mant}\times10^{{{int(exponent)}}}$'
    return f'{x:.{d}f}'


def interval(r):
    return '['+f(r['ci_low'])+', '+f(r['ci_high'])+']'


LABELS = {'30m_ols_B_D_s42':r'30分OLS B$\to$D', '30m_lstm_B_D_s42':r'30分LSTM B$\to$D',
          'daily2daily_B_D':r'日频 B$\to$D', 'intraday60m2daily_B_D':r'日内60分 B$\to$D',
          'resolution_B':r'日频$\to$日内：B', 'resolution_D':r'日频$\to$日内：D'}
TASK = {'30m':'下一30分钟','daily2daily':'日频至次日','intraday10m2daily':'10分至次日',
        'intraday30m2daily':'30分至次日','intraday60m2daily':'60分至次日'}
SCHEME={'single':'S','universal':'U','augmented':'A'}
PRIMARY=list(LABELS)


def table(caption, heads, rows, spec=None, label=None, note='', long=False, size='footnotesize'):
    spec=spec or 'l'+'r'*(len(heads)-1)
    head=' & '.join(heads)+r'\\'
    body='\n'.join(' & '.join(map(str,row))+r'\\' for row in rows)
    if long:
        code=(f'\\begingroup\\{size}\n\\begin{{longtable}}{{{spec}}}\n\\caption{{{caption}}}'
              +(f'\\label{{{label}}}' if label else '')+r'\\'+'\n'+r'\toprule'+'\n'+head+r'\midrule\endfirsthead'
              +'\n'+r'\multicolumn{'+str(len(heads))+r'}{c}{'+caption+r'（续）}\\\toprule'+'\n'+head+r'\midrule\endhead'+'\n'
              +r'\bottomrule\endfoot'+'\n'+body+'\n'+r'\end{longtable}\endgroup')
    else:
        code=(f'\\begin{{table}}[htbp]\\centering\\{size}\n\\caption{{{caption}}}'
              +(f'\\label{{{label}}}' if label else '')+f'\n\\begin{{tabular}}{{{spec}}}\\toprule\n'+head
              +r'\midrule'+'\n'+body+'\n'+r'\bottomrule\end{tabular}')
    if note: code+='\n'+r'\note{'+note+'}'
    if not long: code+='\n'+r'\end{table}'
    return code


def main():
    validation=readjson(REPORT/'validation.json')
    if validation['status']!='passed' or validation['completed_window_artifacts']!=75:
        raise ValueError('robustness report incomplete')
    # Verify the actual published evidence before using rounded values.
    for path,sha in validation['output_hashes'].items():
        if digest(path)!=sha: raise ValueError(f'changed robustness evidence {path}')
    evidence=readcsv(REPORT/'thesis_evidence.csv')
    core={r['comparison']:r for r in evidence}
    paired=readcsv(REPORT/'paired_comparisons.csv')
    groups=readcsv(REPORT/'group_effects.csv')
    contrasts=readcsv(REPORT/'group_contrasts.csv')
    windows=readcsv(REPORT/'window_consistency.csv')
    summary=readcsv(REPORT/'model_summary.csv')
    profile=readcsv(CORE/'classification.csv')
    members=readcsv(CORE/'members.csv')
    coverage=readcsv(REPORT/'sample_coverage.csv')
    tails=readcsv(REPORT/'tail_concentration.csv')
    sections={}
    sections['sample_table']=table('样本筛选与分类构成',['层次','股票数','说明'],[
        ['可用研究基础层候选','100','按全期日均成交额排序'],['固定基准','81','剔除起点不足14股、长期缺口5股'],
        ['81股板块','69 / 12','主板 / 创业板；无科创板'],['81股行业','27类','其中12个单例行业'],
        ['行业核心','69','15个非单例行业'],['69股板块','59 / 10','主板 / 创业板'],
        ['69股流动性','22 / 24 / 23','高 / 中 / 低；沿用81股首次测试前分组']],spec='lrl')
    sections['clock_note']=r'''基础分钟索引为0至240。上午索引0对应09:30锚点，1至120产生120个相邻分钟收益；下午索引121对应13:01锚点，122至240产生119个收益。两段分别计算，完整日合计239个有效收益，不将下午锚点与上午末价格相连。日频RV因此汇总239项，其与10、30、60分钟原始区间RV的日合计已经过独立一致性验收。'''
    common=readcsv(OLD/'commonality_daily_intraday/comparison_summary.csv')
    common=sorted(common,key=lambda r:['daily','10m','30m','60m'].index(r['frequency']))
    sections['commonality_table']=table('相同104个月上的共同性比较', ['频率','平均调整$R^2$','月度标准差','较日频差','95\%区间'],[
        [r['frequency'],f(r['mean_monthly_stock_equal_adjusted_r_squared'],4),f(r['std_over_months'],4),
         f(r['mean_difference_vs_daily'],4),'--' if r['frequency']=='daily' else '['+f(r['difference_vs_daily_block_bootstrap_ci_low'],4)+', '+f(r['difference_vs_daily_block_bootstrap_ci_high'],4)+']'] for r in common],
        spec='lrrrr',note='均值差使用6个月非循环移动块、2,000次重采样。该设置不同于后文预测损失的5日循环块、5,000次。月度标准差不是置信区间。')
    coords=' '.join(f"({i},{r['mean_monthly_stock_equal_adjusted_r_squared']})" for i,r in enumerate(common))
    sections['commonality_figure']=rf'''\begin{{figure}}[htbp]\centering
\begin{{tikzpicture}}\begin{{axis}}[width=12cm,height=6cm,ybar,bar width=18pt,ymin=0,ymax=.65,xtick={{0,1,2,3}},xticklabels={{日频,10分钟,30分钟,60分钟}},ylabel={{月度股票等权平均调整$R^2$}},enlarge x limits=.25,nodes near coords,nodes near coords style={{font=\small}},every axis plot/.append style={{fill=navy,draw=navy}},ymajorgrids=true,grid style={{gray!20}}]
\addplot coordinates {{{coords}}};\end{{axis}}\end{{tikzpicture}}
\caption{{固定81股的描述性共同性水平}}\note{{绘图数据与上表一致。同期解释度不等于未来预测增量。}}\end{{figure}}'''
    baseline={h:readjson(OLD/f'horizon={h}/summary.json') for h in [10,30,60]}
    order=['sarima','har','ols','lasso','xgboost','mlp','lstm']
    def baserows(h):
        rows=sorted(baseline[h],key=lambda r:(order.index(r['candidate'].rsplit('_',1)[0]),['single','universal','augmented'].index(r['candidate'].rsplit('_',1)[1])))
        return [[r['candidate'].rsplit('_',1)[0].upper(),SCHEME[r['candidate'].rsplit('_',1)[1]],f(r['qlike']),f(r['log_mse']),f(r['ru_percent'])] for r in rows]
    sections['baseline30']=table('81股下一30分钟完整模型结果',['模型','方案','QLIKE','log-MSE','RU(\%)'],baserows(30),'llrrr','tab:baseline30',note='81股，696,314个共同键。RU为无交易成本效用代理，非实际策略收益。均值排序不替代配对显著性。')
    sections['frequency_best']=table('三个下一交易区间任务的冻结候选与最低QLIKE',['任务','候选数','共同键','最低模型','QLIKE'],[
        [f'{h}分钟',str(len(baseline[h])),f"{baseline[h][0]['n']:,}",
         min(baseline[h],key=lambda r:r['qlike'])['candidate'].replace('_',' '),f(min(r['qlike'] for r in baseline[h]))] for h in [10,30,60]],spec='lrrlr')
    nd=readcsv(OLD/'nextday_nonlinear/summary.csv')
    nd=sorted(nd,key=lambda r:(list(TASK).index(r['task']),r['model'],r['scheme']))
    sections['nextday24']=table('81股次日非线性模型的完整24项比较',['输入','模型','方案','QLIKE','log-MSE'],[
        [TASK[r['task']],r['model'].upper(),SCHEME[r['scheme']],f(r['stock_equal_qlike']),f(r['stock_equal_log_mse'])] for r in nd],spec='lllrr',long=True,note='所有方案同87,388个次日评价键。日内输入保留此前19日与当日分段；这里A表示Augmented。')
    ab=readcsv(OLD/'figure12_lstm_ablation/summary.csv')
    names={'full':'完整模型','drop_open60m':'移除开盘','drop_close60m':'移除收盘','drop_early_afternoon60m':'移除午后首段'}
    sections['ablation_table']=table('既有60分钟LSTM次日重训消融',['规格','QLIKE','相对完整模型恶化'],[[names.get(r['variant'],r['variant']),f(r['stock_equal_qlike']),f(r['delta_qlike_vs_full'])] for r in ab],spec='lrr',note='既有已完成重训产物，本轮未重训。开盘与收盘的直接区间依据旧报告日度损失序列，与全样本股票等权差的权重不完全相同。')
    sections['core_summary']=table('69股所有核心输入方案的平均损失',['任务','模型','方案','QLIKE','log-MSE'],[[TASK[r['task']],r['model'].upper(),r['scheme'],f(r['qlike']),f(r['log_mse'])] for r in sorted(summary,key=lambda r:(list(TASK).index(r['task']),r['model'],r['scheme']))],spec='lllrr',long=True)
    sections['primary_comparisons']=table('六项核心比较：QLIKE改善及推断',['比较','改善','95\%区间','Holm $p$','改善股'],[[LABELS[c],f(core[c]['improvement']),interval(core[c]),f(core[c]['p_holm'],4),core[c]['stocks_improved']+'/69'] for c in PRIMARY],spec='lrrrr',note='区间为逐项95\%区间；Holm调整主比较族的$p$值，不把单项区间称为联合覆盖区间。30分钟两项与次日四项分别校正。')
    coords=' '.join(f"({i},{core[c]['improvement']})" for i,c in enumerate(PRIMARY))
    # Numeric comparison IDs avoid crowding six text labels inside a figure.
    sections['primary_figure']=rf'''\begin{{figure}}[htbp]\centering\begin{{tikzpicture}}
\begin{{axis}}[width=13cm,height=6cm,xtick={{0,1,2,3,4,5}},xticklabels={{OLS行业,LSTM行业,日频行业,日内行业,分辨率B,分辨率D}},x tick label style={{rotate=18,anchor=east,font=\footnotesize}},ylabel={{股票等权QLIKE改善}},ymajorgrids=true,grid style={{gray!20}},enlarge x limits=.12]
\addplot[only marks,mark=*,color=navy,error bars/.cd,y dir=both,y explicit] coordinates {{'''+ ' '.join(f"({i},{core[c]['improvement']}) += (0,{float(core[c]['ci_high'])-float(core[c]['improvement'])}) -= (0,{float(core[c]['improvement'])-float(core[c]['ci_low'])})" for i,c in enumerate(PRIMARY))+r'''};
\addplot[gray,domain=-.4:5.4] {0};\end{axis}\end{tikzpicture}
\caption{核心比较的5日块95\%区间}\note{正值表示扩展模型改善。分辨率B/D为日频输入损失减日内60分钟输入损失。}\end{figure}'''
    capacity=[c for c in core if ('_B_E' in c or '_E_D' in c)]
    def clabel(c):
        for prefix,name in [('30m_lstm','30分LSTM'),('daily2daily','日频'),('intraday60m2daily','日内60分')]:
            if c.startswith(prefix):return name+' '+('B$\\to$E' if '_B_E' in c else 'E$\\to$D')
        return tex(c)
    sections['capacity_table']=table('LSTM等宽容量补充比较',['比较','改善','95\%区间','改善股'],[[clabel(c),f(core[c]['improvement']),interval(core[c]),core[c]['stocks_improved']+'/69'] for c in capacity],spec='lrrr',note='全部作为探索性比较，不从中选择有利参照替代B/D主比较。')
    sections['nextday_figure']=r'''\begin{figure}[htbp]\centering\begin{tikzpicture}\begin{axis}[width=11cm,height=6cm,xtick={0,1},xticklabels={日频20位置,日内23位置},ylabel={股票等权QLIKE},enlarge x limits=.2,ymajorgrids=true,grid style={gray!20},legend style={at={(.98,.98)},anchor=north east}]
'''
    for scheme,color in [('B','navy'),('D','rust')]:
        vals=[next(r['qlike'] for r in summary if r['task']==task and r['scheme']==scheme) for task in ['daily2daily','intraday60m2daily']]
        sections['nextday_figure']+=rf'\addplot[color={color},mark=*,thick] coordinates {{(0,{vals[0]}) (1,{vals[1]})}};\addlegendentry{{方案{scheme}}}'+'\n'
    sections['nextday_figure']+=r'\end{axis}\end{tikzpicture}\caption{69股同标签次日输入交叉比较}\note{线段连接两个输入方案的总体均值，并非时间序列。}\end{figure}'
    cv=[]
    for task in ['30m','daily2daily','intraday60m2daily']:
        rows=[r for r in coverage if r['task']==task]
        potential=sum(int(r['potential_rows']) for r in rows); eligible=sum(int(r['eligible_rows']) for r in rows)
        cv.append([TASK[task],f'{potential:,}',f'{eligible:,}',f'{potential-eligible:,}','100\%'])
    sections['robust_validation']=table('本次完整性验收与预测覆盖',['任务','潜在网格键','合资格键','资格排除','预测覆盖'],cv,'lrrrr',note=f"15方案、75窗；140项数值对照最大差${validation['max_replication_abs_error']:.2g}$。预测覆盖分母是合资格键。无新增训练，历史重载验收与现有文件哈希一致。")
    q=lambda c,b,m='qlike':next(r for r in paired if r['comparison']==c and int(r['block_days'])==b and r['metric']==m)
    sections['robust_blocks']=table('块长度敏感性：QLIKE逐项95\%区间',['比较','1日块','5日块','10日块'],[[LABELS[c],interval(q(c,1)),interval(q(c,5)),interval(q(c,10))] for c in PRIMARY],spec='lrrr',note='每种块长均5,000次同步循环日期块。补充块长不替换5日主设定。',size='scriptsize')
    sections['robust_metrics']=table('指标敏感性：log-MSE改善',['比较','改善','5日块95\%区间'],[[LABELS[c],f(q(c,5,'log_mse')['improvement']),interval(q(c,5,'log_mse'))] for c in PRIMARY],spec='lrr',note='辅助指标区间属于探索性，不使用其显著性替代主QLIKE结论。')
    sections['robust_coverage']=table('核心收益的股票、行业与窗口覆盖',['比较','改善股','正向行业','正向窗口','逐股中位改善'],[[LABELS[c],core[c]['stocks_improved']+'/69',core[c]['positive_industries']+'/15',core[c]['positive_windows']+'/5',f(core[c]['median_stock_improvement'])] for c in PRIMARY],spec='lrrrr')
    ranges=lambda r,a:'['+f(r['leave_'+a+'_min'])+', '+f(r['leave_'+a+'_max'])+']'
    sections['robust_leaveone']=table('逐一留出的QLIKE改善范围',['比较','留一股票','留一行业','留一窗口'],[[LABELS[c],ranges(core[c],'ts_code'),ranges(core[c],'industry'),ranges(core[c],'window')] for c in PRIMARY],spec='lrrr',size='scriptsize',note='范围为每次留出后的点估计最小值与最大值，不是置信区间；模型没有重新估计。')
    sub=[r for r in groups if r['comparison'] in PRIMARY[:2] and r['metric']=='qlike' and r['dimension'] in ['market','liquidity_group']]
    sections['robust_groups']=table('30分钟行业增量的板块与流动性分组',['模型','类别','股数','改善','95\%区间'],[[r['comparison'].split('_')[1].upper(),r['group'],r['stocks'],f(r['improvement']),interval(r)] for r in sub],spec='llrrr',long=True,note='高、中、低均为固定高流动性池内部组别；细行业结果见附录。')
    con=[r for r in contrasts if r['comparison'] in PRIMARY and r['metric']=='qlike']
    sections['robust_contrasts']=table('直接组间改善差（探索性）',['比较','组间方向','改善差','95\%区间'],[[LABELS[r['comparison']],tex(r['contrast']),f(r['improvement']),interval(r)] for r in con],spec='llrr',long=True,size='scriptsize',note='本表板块方向为创业板减主板，流动性方向为高组减低组。正值表示前一组改善更大。未作所有探索性比较的联合校正。')
    wval=lambda c,w:next(r for r in windows if r['comparison']==c and r['metric']=='qlike' and int(r['window'])==w)['improvement']
    sections['robust_windows']=table('五窗口QLIKE改善方向与幅度',['比较','窗1','窗2','窗3','窗4','窗5'],[[LABELS[c]]+[f(wval(c,w)) for w in range(5)] for c in PRIMARY],spec='lrrrrr',size='scriptsize',note='窗口编号在正文从1计，对应源文件0至4。末窗较短，总体均值不是本表五列等权平均。')
    sections['robust_window_figure']=r'\begin{figure}[htbp]\centering\begin{tikzpicture}\begin{axis}[width=13cm,height=6cm,xtick={1,2,3,4,5},xlabel={测试窗口},ylabel={QLIKE改善},ymajorgrids=true,grid style={gray!20},legend style={at={(.02,.98)},anchor=north west,font=\small}]'+'\n'
    for c,color,label in [(PRIMARY[0],'navy','OLS行业'),(PRIMARY[1],'rust','LSTM行业')]:
        coords=' '.join(f'({w+1},{wval(c,w)})' for w in range(5))
        sections['robust_window_figure']+=rf'\addplot[color={color},mark=*,thick] coordinates {{{coords}}};\addlegendentry{{{label}}}'+'\n'
    sections['robust_window_figure']+=r'\addplot[gray,domain=1:5,forget plot] {0};\end{axis}\end{tikzpicture}\caption{30分钟行业增量的窗口差异}\end{figure}'
    sections['robust_tail']=table('对称剔除最高1\%损失日期的压力测试',['比较','完整样本','排除11日后','剩余/原改善'],[[LABELS[c],f(core[c]['improvement']),f(core[c]['without_tail_dates_improvement']),f(float(core[c]['without_tail_dates_improvement'])/float(core[c]['improvement']),2)] for c in PRIMARY],spec='lrrr',note='日期按两模型对称平均QLIKE选择，同步移除全部股票对应日期。比例在原改善接近零时不稳定，不作经济量解释；完整样本仍为主表。')
    sections['robust_conclusion']=r'''OLS的行业收益在三种块长区间中为正，留一股票、行业与窗口后的均值均保持正向，剔除11个尾部日期后仍为0.003209。LSTM的30分钟行业收益在所有块长下区间跨零，留一股票与行业后均值仍为负，而留一窗口结果可以跨越零；其log-MSE区间为正，说明指标之间存在差异。次日分辨率B与D的三种块长区间均为正，留一窗口最小改善分别为0.000712和0.000549，尾部日期剔除后仍为0.002111和0.001803。因此，日内至次日信息的总体收益具有较一致的复核支持，但并非每个窗口均为正。两个次日行业增量仍不明确，其中日频版本剔除尾部日期后转为微正，进一步说明其方向不稳定。'''
    sections['contribution_table']=table('与参照论文和作者代码的关系',['内容','来源','本文增加的内容'],[
        ['S/U/A与次日任务','参照论文已有','A股适配及条件性证据'],['HAR/OLS/LASSO/MLP','公开源码主线','时钟、数据接口与执行审计'],['LSTM/XGBoost等','论文参数或方程','可执行补充与真实参数披露'],['69股A至D','本研究设计','固定成员的行业条件增量'],['等宽E','本研究设计','重复输入参数化诊断'],['分类与跨期覆盖','本研究评价','分组、留一与尾部证据'],['日频/日内×行业','本研究交叉对照','共同次日标签的增量比较']],spec='lll',size='scriptsize')
    sections['all_baselines']='\n'.join(table(f'下一{h}分钟全部冻结候选',['模型','方案','QLIKE','log-MSE','RU(\%)'],baserows(h),'llrrr',long=True) for h in [10,30,60])
    ndall=readcsv(OLD/'intraday2daily_full/summary.csv')
    sections['all_nextday']='\n'.join(table(f'{h}分钟日内至次日完整模型表',['模型','方案','QLIKE均值','股中位QLIKE','log-MSE'],[[r['model'].upper(),SCHEME[r['scheme']],f(r['stock_equal_qlike']),f(r['stock_median_qlike']),f(r['stock_equal_log_mse'])] for r in ndall if r['task']==f'intraday{h}m2daily'],'llrrr',long=True) for h in [10,30,60])
    traditional=readcsv(OLD/'nextday_robustness/summary.csv')
    sections['all_robust_models']=table('次日SHAR/HARQ与ARIMA完整补充结果',['输入','模型','方案','QLIKE','log-MSE'],[[TASK[r['task']],r['model'].upper(),SCHEME[r['scheme']],f(r['stock_equal_qlike']),f(r['stock_equal_log_mse'])] for r in traditional],spec='lllrr',long=True)
    industry=[r for r in groups if r['comparison'] in PRIMARY[:2] and r['metric']=='qlike' and r['dimension']=='industry']
    sections['all_industries']=table('30分钟OLS与LSTM的行业B/D效应',['模型','行业','股数','改善股','改善','95\%区间'],[[r['comparison'].split('_')[1].upper(),r['group'],r['stocks'],r['stocks_improved'],f(r['improvement']),interval(r)] for r in industry],spec='llrrrr',long=True)
    prof={r['ts_code']:r for r in profile}
    sections['members']=table('行业核心69股成员及冻结分类',['代码','行业','行业股数','板块','流动性'],[[r['ts_code'],r['industry'],r['industry_size'],prof[r['ts_code']]['market'],prof[r['ts_code']]['liquidity_group']] for r in members],spec='llrll',long=True)
    runrows=[]
    for task,model in [('30m','ols'),('30m','lstm'),('daily2daily','lstm'),('intraday60m2daily','lstm')]:
        for scheme in 'BD':
            for w in range(5):
                loc=CORE/f'runs/task={task}/model={model}/scheme={scheme}/seed=42/window={w}'
                meta=readjson(loc/'models.json'); measure=readjson(loc/'complete.json')
                train=meta['training'];runrows.append([TASK[task],model.upper(),scheme,str(w+1),str(train.get('best_epoch','--')),f(measure['seconds'],1),f(float(measure['peak_rss_bytes'])/2**30,2)])
    sections['run_details']=table('核心B/D的40项窗口执行记录',['任务','模型','方案','窗','最佳epoch','秒','峰值GiB'],runrows,spec='lllrrrr',long=True)
    sections['evidence_index']=r'''\begin{longtable}{p{3.0cm}p{10.5cm}}\caption{论文主要证据入口}\\\toprule 内容&项目内路径\\\midrule\endfirsthead\toprule 内容&项目内路径\\\midrule\endhead
81股基线&\path{artifacts/research_v3_author/reports_current/horizon=30/summary.json}\\
次日非线性&\path{artifacts/research_v3_author/reports_current/nextday_nonlinear/summary.csv}\\
共同性&\path{artifacts/research_v3_author/reports_current/commonality_daily_intraday/comparison_summary.csv}\\
行业原始实验&\path{artifacts/research_v3_author/industry_core_frozen_v1/runs/}\\
本轮稳健性&\path{output/}行业核心实验/现有预测稳健性复核/\path{REPORT.md}\\
机器可读主结论&\path{output/}行业核心实验/现有预测稳健性复核/\path{thesis_evidence.csv}\\
来源及复算验收&\path{output/}行业核心实验/现有预测稳健性复核/\path{validation.json}\\
模型详细审计&\path{docs/thesis/}模型训练参数来源与稳健性设计\path{_2026-10-04.md}\\
表图构建&\path{scripts/build_thesis_empirical_assets.py}\\
稳健性复算&\path{scripts/report_industry_existing_robustness.py}\\\bottomrule\end{longtable}'''
    cards=[]
    for c in PRIMARY:
        r=core[c]
        problem='控制市场后的LOO行业预测增量' if 'B_D' in c else '同次日目标下的日内输入分辨率价值'
        inp='个股、固定81股市场及LOO同行历史' if 'B_D' in c else '20个日频位置与19日加4个日内位置'
        cards.append(r'\subsection{'+LABELS[c]+'}\n'+f'研究问题为{problem}。输入为{inp}；训练成员固定69股，行业标签为静态15类。处理沿用前向填充、全样本0.1\\%/99.9\\%截尾、对数目标及原点和目标非零资格。模型为'+('OLS完整拟合段估计' if '_ols_' in c else '两层128/64 LSTM，训练归一化、验证早停、batch1,024、种子42')+'。\n\n'
          +f"输出为五窗共同预测与逐键损失，股票等权QLIKE改善{f(r['improvement'])}，95\\%区间{interval(r)}，改善股票{r['stocks_improved']}/69，正向窗口{r['positive_windows']}/5。"
          +'结论需结合主文主比较族校正、辅助指标及压力测试；当前证据是给定协议和模型规格下的预测差异。限制包括静态标签、固定池与全样本处理、未来零资格、单次初始化以及已查看的历史测试。该卡片不把分类差异或模型响应解释为经济机制的因果效应。\n')
    sections['experiment_cards']='\n'.join(cards)
    mainpath=OUT/'论文初稿.tex'
    text=mainpath.read_text()
    declared=re.findall(r'%<AUTO:([^>]+)>',text)
    if set(declared)!=set(sections):raise ValueError(f'auto block mismatch {set(declared)^set(sections)}')
    for name,block in sections.items():
        pattern=rf'(%<AUTO:{name}>\n).*?(%</AUTO:{name}>)'
        text,count=re.subn(pattern,lambda m:m[1]+block+"\n"+m[2],text,flags=re.S)
        if count!=1: raise ValueError(f'nonunique block {name}')
    mainpath.write_text(text)
    OUT.mkdir(exist_ok=True)
    datadir=OUT/'data';datadir.mkdir(exist_ok=True)
    for name in ['thesis_evidence.csv','paired_comparisons.csv','model_summary.csv','window_consistency.csv']:
        (datadir/name).write_bytes((REPORT/name).read_bytes())
    validation_out={'date':'2026-10-04','status':'sources_verified','inputs':SOURCES,'source_sha256':digest(mainpath),
                    'data_blocks':len(sections),'tables':text.count('\\caption{'),
                    'chinese_characters':len(re.findall('[\u4e00-\u9fff]',text)),
                    'main_chapters':len(re.findall(r'^\\chapter\{',text.split('\\appendix')[0],flags=re.M)),
                    'script_sha256':digest(Path(__file__))}
    atomic_json(validation_out,OUT/'数据来源与构建验收.json')
    print({k:v for k,v in validation_out.items() if k!='inputs'})


if __name__=='__main__':main()
