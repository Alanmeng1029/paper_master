"""M4: integrate only independently validated complete results into proposal sources."""
from pathlib import Path
import json
import re
import shutil
import polars as pl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from intraday_volatility.industry_core import digest


def main():
    project=Path(__file__).resolve().parent.parent
    source=project/'output/行业核心实验/全量结果';proposal=project/'output/开题报告'
    validation=json.loads((source/'validation.json').read_text())
    if validation['status']!='passed' or validation['pilot']:raise ValueError('M4 requires complete validated results')
    for path,expected in {**validation['input_hashes'],**validation['output_hashes']}.items():
        if digest(path)!=expected:raise ValueError('changed result evidence')
    comparisons=pl.read_csv(source/'paired_comparisons.csv').filter(pl.col('block_days')==5)
    def row(name):
        selected=comparisons.filter(pl.col('comparison')==name)
        if selected.height!=1:raise ValueError(f'missing contrast {name}')
        return selected.row(0,named=True)
    names30=['30m_ols_B_D_s42','30m_lstm_B_D_s42','30m_lstm_B_E_s42','30m_lstm_E_D_s42']
    namesday=['daily2daily_B_D','intraday60m2daily_B_D','resolution_B','resolution_D']
    labels30=['OLS B→D','LSTM B→D','LSTM B→E','LSTM E→D']
    labelsday=['日频 B→D','日内60m B→D','B：日频→日内','D：日频→日内']
    plt.rcParams['font.family']='PingFang SC';plt.rcParams['axes.unicode_minus']=False
    def plot(names,labels,stem):
        rows=[row(n) for n in names];fig,ax=plt.subplots(figsize=(6,3.6));x=list(range(len(rows)))
        ax.errorbar([r['improvement'] for r in rows],x,xerr=[[max(0,r['improvement']-r['ci_low']) for r in rows],[max(0,r['ci_high']-r['improvement']) for r in rows]],fmt='o',color='#045073',capsize=3)
        ax.set_yticks(x,labels);ax.invert_yaxis();ax.axvline(0,color='gray',linewidth=1);ax.set_xlabel('QLIKE改善及5日块95%区间');ax.spines[['top','right']].set_visible(False);fig.tight_layout()
        for extension in ['pdf','png']:fig.savefig(proposal/f'figures/{stem}.{extension}',dpi=200,bbox_inches='tight')
        plt.close(fig)
        return rows
    rows30=plot(names30,labels30,'core_industry');rowsday=plot(namesday,labelsday,'core_nextday')
    data=proposal/'figures/data';shutil.copyfile(source/'paired_comparisons.csv',data/'industry_core_comparisons.csv');shutil.copyfile(source/'model_summary.csv',data/'industry_core_summary.csv')
    (data/'industry_core_sources.json').write_text(json.dumps({'source':str(source),'validation_sha256':digest(source/'validation.json'),'input_hashes':validation['input_hashes']},ensure_ascii=False,indent=2))
    tex=[];md=[]
    for num,title,stem,rows,labels in [(24,'行业扩展：下一30分钟的条件信息增量','core_industry',rows30,labels30),(25,'次日扩展：分辨率与行业信息的分别比较','core_nextday',rowsday,labelsday)]:
        table_rows='\n'.join(f"{label} & {r['improvement']:+.5f} & {r['stock_improved_fraction']:.0%}".replace('%',r'\%')+r'\\' for label,r in zip(labels,rows))
        note='69股、15个静态行业；B=自身与市场，D=B加排除自身的行业历史。5日同步日期块95%区间未经多重校正，结果为探索性历史证据。'
        if num==24:note+='OLS/LSTM的B与D比较另作Holm校正。E=B加重复市场，为同宽探索性对照；结果基于单次随机初始化。'
        else:note+='所有方案预测同一次日全天RV，仅改变历史分辨率与行业输入。p值对四项次日比较作Holm校正，与81股表分开评价。'
        takeaway=('改善为基准损失减扩展损失。OLS加入行业后改善约1.34\\%，五个窗口方向均为正。LSTM行业方案D未优于同宽重复市场方案E，行业收益具有模型差异。' if num==24 else '本页均为LSTM共享模型。B、D下日内输入较日频分别降低QLIKE约2.30\\%、2.47\\%，校正p为0.035、0.046。改善覆盖4/5、3/5窗口。新增行业输入的区间跨0，尚无明确正增量。')
        tex.append(r'\begin{frame}{'+title+'}\n'+r'\begin{columns}[T]\begin{column}{0.53\textwidth}\includegraphics[width=\linewidth]{figures/'+stem+'.pdf}'+r'\end{column}\begin{column}{0.46\textwidth}\fontsize{8}{11}\selectfont\setlength{\tabcolsep}{3pt}'+ '\n'+r'\begin{tabular}{lrr}\toprule 对照 & 改善 & 改善股占比\\\midrule'+'\n'+table_rows+'\n'+r'\bottomrule\end{tabular}\par\medskip '+takeaway+r'\end{column}\end{columns}\sourcenote{'+note.replace('%',r'\%')+r'}\end{frame}'+'\n')
        md.append(f'## 第{num}页：{title}\n\n![{title}](figures/{stem}.png)\n\n| 对照 | QLIKE改善 | 95%区间 | 改善股占比 |\n|---|---:|---|---:|\n'+''.join(f"| {label} | {r['improvement']:+.6f} | [{r['ci_low']:.6f}, {r['ci_high']:.6f}] | {r['stock_improved_fraction']:.1%} |\n" for label,r in zip(labels,rows))+'\n'+takeaway+'\n\n'+note+'\n\n')
    frames=proposal/'main_results_frames.tex';parts=frames.read_text().split(r'\begin{frame}')
    if len(parts)<4:raise ValueError('existing three core result frames missing')
    frames.write_text(parts[0]+r'\begin{frame}'+(r'\begin{frame}'.join(parts[1:4]))+'\n'+''.join(tex))
    manuscript=proposal/'开题汇报_完整内容稿.md';old=manuscript.read_text();old=re.split(r'^## 第24页：',old,flags=re.M)[0];manuscript.write_text(old+''.join(md))
    report=proposal/'开题报告.md';old=report.read_text().split('## 六、本轮行业核心与次日验证完成情况')[0].rstrip()
    addition='\n\n## 六、本轮行业核心与次日验证完成情况\n\n本轮沿用原冻结协议，统一69股、15个非单例静态行业完成OLS/LSTM行业输入对照及两类次日LSTM验证，共75项窗口拟合。市场成分固定81股，行业历史排除目标股自身。模型和完整评价资格保持相同，新增变量效应与训练成员变化参照分开呈现。历史测试集已经查看，以下结论属于探索性证据。\n\n'
    addition+='### 6.1 行业增量、容量对照与次日验证\n\n'
    addition+='\n'.join(f"- {label}：股票等权QLIKE改善{r['improvement']:+.6f}，5日同步日期块95%区间[{r['ci_low']:.6f}, {r['ci_high']:.6f}]；改善股票占比{r['stock_improved_fraction']:.1%}。" for label,r in zip(labels30+labelsday,rows30+rowsday))
    addition+='\n\n### 6.2 结果一致性与贡献边界\n\nOLS控制市场后的行业增量在五个窗口均为正，69股中49股、15个行业中11个行业平均改善，Holm校正p=0.006。逐一留出股票或行业后，改善仍为正。LSTM仅26股、4个行业及2个窗口改善，区间跨零；不能将OLS的结论外推至非线性模型。LSTM重复市场等宽对照E优于B和D，表明通道宽度或优化路径本身可能影响结果，尚不能据此断言LSTM已吸收全部行业信息。\n\n探索性直接组间比较显示：OLS行业增量在低流动性组高于高组，低减高约0.006824，95%区间[0.002046,0.014220]；主板高于创业板约0.003704，区间[0.001103,0.006913]。这些类别差异未作为确认性主比较，不据此声称制度因果。LSTM相应组间差区间均跨零。\n\n在共同次日标签上，60分钟日内输入相对日频输入的QLIKE下降约2.30%（B）和2.47%（D），四项次日比较族内Holm校正p分别为0.035和0.046；改善覆盖48股和50股。B、D分别4/5和3/5窗口改善，收益并非每期成立。日频和日内任务的行业B/D增量均接近零且区间跨零，当前证据不支持行业通道进一步改善次日LSTM。两类序列长度为20与23位置，结果评价的是既有序列组织方案的整体分辨率价值，尚非完全等结构的时间分辨率因果识别。\n\n本轮贡献是固定训练池下的信息通道对照、等宽重复市场诊断、分类与时间一致性检验，以及同标签的日频/日内交叉比较。OLS仍是OLS，LSTM沿用既有结构；贡献不表述为新算法。模型和任务之间的差异形成共同信息条件性价值的实证证据。\n\n### 6.3 后续论文工作\n\n接下来形成结果与异质性章节，核对研究问题和证据链，补齐行业字段来源与数据说明；训练期截尾、零目标和历史选池修正须另设版本，不与原冻结主表混合。GNNHAR及其他结构候选仍属可选后续研究，尚未训练；本轮按用户要求仅使用种子42，不开展额外种子实验。确认性结论需事前冻结新的独立评价设计，已有测试结果继续标记探索性。\n'
    addition+='\n\n重复市场等宽对照、行业/板块/流动性区间、五窗口方向、尾部集中度和留一诊断均完整保留，不能仅凭平均数或者单组显著性概括一致性。原全样本选池、全样本截尾、目标零值排除及静态行业历史有效性限制仍适用。正、负或接近零均作为研究结论，不将新增模型名称当成算法创新。详细输入、处理、来源、模型、逐窗口输出和检查点见output/行业核心实验/全量结果/实验卡片.md；逐键损失及全部统计表可独立复算。\n'
    old=old.replace('拟在同一训练池和架构下设置自身、自身＋市场、自身＋行业、自身＋市场＋行业四组输入，以最后两组与对应基准的比较识别行业增量', '本轮已在同一69股共享训练池和架构下完成自身、自身＋市场、自身＋行业、自身＋市场＋行业四组输入，以B/D作为控制市场后的行业预测增量核心比较')
    old=old.replace('拟通过固定训练池的四通道实验识别控制市场后的行业增量', '已通过固定69股训练池的四组输入实验检验控制市场后的行业增量')
    report.write_text(old+addition)
    builder=proposal/'build_slides.py';text=builder.read_text().replace('assert len(slides)==24','assert len(slides) in (24,25)').replace("assert result.count('\\\\begin{frame}')==24", "assert result.count('\\\\begin{frame}')==len(slides)").replace("print('Wrote 24-page SimplePlus deck.')","print(f'Wrote {len(slides)}-page SimplePlus deck.')");builder.write_text(text)
    (project/'output/行业核心实验/开题整合记录.json').write_text(json.dumps({'status':'sources_updated','slides':25,'report_source':str(report),'evidence':str(source/'validation.json'),'note':'compile and inspect PDFs before final delivery'},ensure_ascii=False,indent=2))
    print({'status':'M4_sources_updated','slides':25})
if __name__=='__main__':main()
