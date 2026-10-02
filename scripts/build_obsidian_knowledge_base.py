from pathlib import Path
import json, re
ROOT = Path(__file__).resolve().parents[1] if Path(__file__).parent.name == 'scripts' else Path.cwd()
KB = ROOT / 'docs/知识库'
# 人工阅读后的分类；状态表示文档用途，不代表重新验收实验。
ROWS = '''
导航|docs/INDEX.md|原文总目录|原有文件索引，查路径时使用；日常阅读从知识库首页开始。|索引
导航|docs/paper_results/INDEX.md|结果旧入口|通往冻结论文结果包的原有入口。|索引
结果|docs/paper_results/current/README.md|冻结结果包入口|定位三频率下一交易区间、次日预测和图表；冻结基线与后续口径敏感性分别阅读。|冻结基线
结果|docs/paper_results/current/RESULTS_SUMMARY.md|冻结基线结果总览|快速查10、30、60分钟排名、次日结果及行业比较；末尾未见股票迁移的缺口描述与同目录STATUS不一致，完成范围以10月1日审阅手册核对。|冻结基线
结果|docs/paper_results/current/ALL_EXPERIMENT_REPORT.md|全部实验综合报告|按原论文表图查完整结果、显著性和限制；需要完整证据时再读长文。|冻结基线
结果|docs/paper_results/current/RESULTS_10MIN.md|10分钟下一段预测|查看10分钟共同样本损失、DM、MCS及尾部表现。|冻结基线
结果|docs/paper_results/current/RESULTS_30MIN.md|30分钟下一段预测|主频率冻结比较；原入口为符号链接，本卡直接链接真实报告。|冻结基线
结果|docs/paper_results/current/RESULTS_60MIN.md|60分钟下一段预测|60分钟冻结比较；原入口为符号链接，本卡直接链接真实报告。|冻结基线
结果|docs/paper_results/current/RESULTS_NEXTDAY.md|次日全天预测|区分Daily2Daily和Intraday2Daily，同标签比较预测精度与经济效用。|冻结基线
结果|docs/paper_results/current/RESULTS_INDUSTRY_POOLING.md|行业池化结果|69股、15行业、五窗口市场与行业方案对比；训练池和输入同时变化，不能单独识别行业变量价值。|扩展结果
结果|docs/paper_results/current/ORIGINAL_PAPER_COMPARISON.md|原论文结论支持度|查哪些原文结论被当前A股实验支持、哪些未支持，以及写作边界。|冻结基线
结果|docs/paper_results/current/FIGURES.md|论文图表索引|按Figure和Table定位PNG、SVG、CSV以及正文采用的修正版本。|图表索引
结果|docs/thesis/研究改进实验结果_2026-09-26.md|最新改进与敏感性结果|优先阅读：异质性、原始目标、训练期截尾、未来零目标补评和偏移敏感性；市场增量依口径变化且区间跨零。|探索性敏感性
实验|docs/paper_results/current/FULL_EXPERIMENT_MATRIX.md|原论文实验矩阵|按表、图、模型和方案定位实验覆盖；这是9月阶段矩阵，不能直接作为10月最新待办。|阶段台账
实验|docs/paper_results/current/STATUS.md|9月冻结状态台账|冻结基线完成范围与后续扩展边界；后续改进进展同时查9月26日结果和10月1日手册。|阶段台账
实验|docs/planning/PRODUCTION_PLAN.md|9月生产与扩展计划|保留冻结基线执行边界与扩展安排；机制图、迁移等进度文字存在版本滞后。|阶段计划
实验|docs/planning/CORE_PAPER_EXPERIMENTS.md|早期核心实验设计|9月14日问题拆解和数据接口设计；其中尚未完成描述是当时快照。|早期设计
实验|docs/thesis/研究改进计划_样本代表性与异质性_2026-09-26.md|代表性与异质性实验设计|读研究问题、分组约定、阶段顺序与停止条件；开头未启动指设计时状态，完成情况看配套结果报告和文末执行记录。|设计与执行记录
实验|docs/author_v3_fixed_universe/LASSO_EXECUTION.md|LASSO执行与验收|查800日滚动、60日更新、Gram实现和资源验证，文末有全量完成记录。|执行记录
实验|docs/author_v3_fixed_universe/ZERO_RV_EXECUTION.md|剔零执行与验收|查零标记、特征一致性、首窗资源和全量验收；它记录旧原点及目标均非零的协议。|执行记录
方法|docs/author_v3_fixed_universe/README.md|固定81复现规范|冻结基线的样本、预处理、标签、模型输入、训练窗口和Rust-Python契约；开头训练进度是早期记录。|基线协议
方法|docs/author_v3_fixed_universe/EVALUATION_PROTOCOL.md|共同样本评价协议|同键同标签、股票等权损失、DM和MCS实现；最新推断权重限制另看10月1日指标说明。|基线协议
方法|docs/author_v3_fixed_universe/ZERO_RV_POLICY_PENDING.md|已确认的基线零值规则|文件名虽含PENDING，正文已确认：训练和评估剔除原点或目标RV为零；后续origin-only补评是独立修正。|基线协议
方法|docs/author_v3_fixed_universe/MODEL_PROVENANCE.md|模型来源与复现边界|区分作者公开代码、论文补充和A股适配；模型有名字不等于有已验收实现。|来源规范
方法|docs/author_v3_fixed_universe/DECISIONS.md|固定池与特征决策|解释固定股票池优先、作者股票数、特征资产策略和旧动态池隔离。|决策记录
方法|docs/paper_results/current/METHOD_AND_PROTOCOL.md|方法原入口|原结果包的方法转接页，完整方法在固定81复现规范。|索引
方法|docs/thesis/开题模型指标与修订路线_2026-10-01.md|模型指标与当前口径|优先阅读：三个信息设计、QLIKE与零值原始分数、共同性定义差异、推断限制和下一步修订。|当前说明
文献|docs/reference/GNNHAR.md|GNNHAR论文详解|图网络HAR相关参考；用于理解潜在扩展，不代表当前项目采用或完成。|参考文献
文献|docs/thesis/文献综述与缺口分析.md|早期综述底稿|按研究脉络了解背景；开头动态池和空白定位已有更新，使用时结合9月17日查漏及最新开题稿。|待结合修订
文献|docs/thesis/参考文献广泛检索与方向查漏_2026-09-17.md|文献查漏与定位修正|优先读贡献边界：已有近邻A股工作，撤回首次和证据为零等过宽表述。|定位修正
写作|docs/thesis/开题报告_基于可编辑源文件修订_2026-10-01.md|最新开题报告|当前仓库开题修订稿；已合并改进结果，拟定题目及姓名导师待确认或填写。|当前草稿
写作|docs/thesis/开题报告.md|旧开题报告|旧9月底稿，保留历史对照；首次和证据为零等定位不宜直接沿用。|旧稿
审计|docs/thesis/实验与代码全链路审阅手册_2026-10-01.md|最新实验代码资产审阅|优先查实际覆盖范围：逐项输入、处理、输出，139行模型单元清单与资产体积；这是文件盘点和审阅标准。|当前盘点
审计|docs/thesis/独立评审意见_2026-09-22.md|独立评审与改进建议|查贡献定位、因果时间口径和关键对照；建议不是已完成实验，后续执行看改进结果。|评审意见
审计|docs/audit/作者实现来源.md|作者源码出处|定位公开作者脚本、固定上游提交和没有公开入口的模型。|来源审计
审计|docs/author_v3_fixed_universe/CODE_FEATURE_TRAINING_AUDIT.md|固定81特征训练审计|查正式特征和训练接口已核验项、历史阻断项及验收门。|阶段审计
审计|docs/author_v3_fixed_universe/MLP_IMPLEMENTATION_AUDIT.md|MLP早期实现审计|查MPS和实现约束；开头首窗及待完成是9月12日过程状态，不是全量最新进度。|阶段审计
审计|docs/author_v3_fixed_universe/REVIEW_BEFORE_FULL_30M.md|30分钟全量前复审|查历史长度、训练样本数、边界和独立验收问题的修订证据。|阶段审计
审计|docs/paper_results/current/ASSETS.md|当前资产规则入口|结果包的资产转接页，实际规则位于artifacts/ASSET_STATUS.md。|索引
历史|docs/author_v3_fixed_universe/ASSET_STATUS.md|早期资产状态|9月13日资产快照，开头进度和引用位置保留过程追踪；最新体积看10月1日盘点。|历史快照
历史|docs/audit/论文实现对照审计.md|V2论文实现审计|原文已注明V2历史审计；不能判断当前固定81实现或最新实验缺口。|已替代
历史|docs/paper_results/2026-09-13/REPORT.md|9月13日30分钟快照|阶段共同性与30分钟结果，保留数值追踪，不作当前完整比较。|冻结历史
历史|docs/paper_results/2026-09-14_60m/REPORT.md|9月14日60分钟快照|早期60分钟候选比较，保留数值追踪，不作最新模型排名。|冻结历史
历史|docs/history/legacy/完整实验规划.md|V2历史实验规划|动态股票池V2设计，已被固定81主线替代。|已替代
历史|docs/history/legacy/技术栈与数据落地方案.md|早期技术栈与数据方案|早期数据落地和工程验证，保留实现背景。|已替代
历史|docs/history/legacy/生产执行计划.md|早期生产执行计划|9月12日生产前过程记录，不作为活动队列。|已替代
历史|docs/history/legacy/资产清单.md|初始资产清单|初始Git快照对应的资产清单，最新体积看10月1日盘点。|已替代
历史|docs/history/rust_v3/Rust_v3_HAR_首轮验收.md|动态池HAR首轮验收|Liquid100历史资源及运行证据，不能作为固定81主结果。|已替代
历史|docs/history/rust_v3/Rust_v3_OLS_流式生产基线.md|动态池OLS生产基线|早期流式性能验证，股票资格存在未来信息问题，已由固定池替代。|已替代
历史|docs/history/rust_v3/Rust_v3_全量特征资源基线.md|早期特征资源基线|单股Liquid100特征资源测量，不直接外推固定81正式耗时。|已替代
历史|docs/history/rust_v3/Rust_v3_生产前报告.md|早期Rust生产前报告|早期待启动状态和资源门槛，仅作过程追踪。|已替代
文献|docs/thesis/文献库.csv|文献结构化清单|原综述配套文献条目，精读时核对来源与当前查漏。|文献资产
文献|docs/thesis/文献增补_2026-09-17.csv|文献增补清单|9月17日查漏配套新增条目与研究方向。|文献资产
实验|docs/thesis/已完成模型实验单元_2026-10-01.csv|139行模型实验清单|逐模型输入、预测、manifest和审阅报告路径；含试产单元，完成范围看对应状态。|当前盘点
审计|docs/thesis/实验资产体积盘点_2026-10-01.csv|实验资产体积清单|10月1日各资产目录体积和格式，判断保留或重建成本。|当前盘点
写作|docs/thesis/latex/开题答辩_12分钟_2026-10-01.tex|12分钟答辩源文件|可编辑LaTeX答辩稿，12页正文、2页备份，姓名导师待填写。|当前草稿
'''
CATEGORIES = {'结果':('01_结果','已经观察到什么'), '实验':('02_实验','怎样设计、运行和记录实验'), '方法':('03_方法','定义、模型、协议和统计量'), '文献':('04_文献','别人的研究与本研究定位'), '写作':('05_论文写作','开题报告和答辩材料'), '审计':('06_审计与资产','实现可信度、证据和磁盘资产'), '历史':('99_历史','旧方案、早期快照和已替代口径'), '导航':('00_导航','原有入口与维护说明')}
rows=[dict(zip(['category','source','title','summary','status'],line.split('|'))) for line in ROWS.strip().splitlines()]

def link(p,label=None):
 p=Path(p).as_posix(); dest=p[:-3] if p.endswith('.md') else p
 return f'[[{dest}|{label or Path(p).stem}]]'

def frontmatter(title,category,status,source=None):
 values={'title':title,'category':category,'status':status,'整理日期':'2026-10-02','tags':['论文知识库',f'分类/{category}']}
 if source: values['source']=source
 return '---\n'+''.join(f'{k}: {json.dumps(v,ensure_ascii=False)}\n' for k,v in values.items())+'---\n\n'

def write(rel,s):
 p=ROOT/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s)

for r in rows:
 src=ROOT/r['source']
 if not src.exists(): raise ValueError(f'缺失来源: {src}')
 # Obsidian 对单文件符号链接的支持有限；链接到真实报告，保留原入口不动。
 target=src.resolve().relative_to(ROOT).as_posix() if src.is_symlink() else r['source']
 r['target']=target
 folder=CATEGORIES[r['category']][0]
 r['card']=f'docs/知识库/{folder}/{r["title"]}.md'
 text=frontmatter(r['title'],r['category'],r['status'],r['source'])+f'# {r["title"]}\n\n{r["summary"]}\n\n'
 text+=f'**文档角色**：{r["category"]} · **用途／版本**：{r["status"]}。\n\n'
 if r['category']=='历史' or r['status'] in ['旧稿','早期设计','阶段计划','阶段审计','待结合修订']:
  text+='> [!warning] 版本提醒\n> 这篇材料含早期状态或已修订表述。判断最新范围，请结合'+link('docs/知识库/06_审计与资产/最新实验代码资产审阅.md','10月1日审阅手册导读')+'。\n\n'
 text+='## 什么时候读\n\n'+({'结果':'需要引用具体发现、损失、置信区间或图表时。','实验':'需要确认实验设计、执行过程或覆盖范围时。','方法':'需要理解一个定义、模型或处理规则为什么这样设定时。','文献':'需要写综述、定位研究缺口或比较已有研究时。','写作':'需要准备开题正文或答辩表达时。','审计':'需要核查代码、资产和证据是否支持结论时。','历史':'需要追溯旧结果、旧实现或早期决策时。','导航':'需要寻找原有目录入口时。'}[r['category']])+'\n\n'
 text+='## 原文与关联\n\n- '+link(target,'打开原文')+'\n- '+link(f'docs/知识库/{folder}/00_分类入口.md',r['category']+'分类入口')+'\n- '+link('00_知识库首页.md','知识库首页')+'\n'
 write(r['card'],text)

# 主题短笔记连接方法、实验、结果，避免仅形成文件目录。
TOPICS=[
 ('三个研究问题','先把三个问题分开：同期共同变化有多强；共享参数训练有无收益；加入市场历史是否有额外收益。共同性回归的调整R²不能替代后两项的样本外预测对照。', ['模型指标与当前口径','最新改进与敏感性结果','最新开题报告']),
 ('Single、Universal与Augmented','Single每股单独拟合；Universal多股共享参数，但输入仍只有自身历史；Augmented在可比架构、训练池和窗口下再加市场历史。Universal对Single识别池化收益，Augmented对Universal识别市场输入增量；跨架构的排名不能直接解释成池化效果。',['模型指标与当前口径','固定81复现规范','行业池化结果']),
 ('RV与预测时间轴','区间RV是分钟对数收益平方和，量纲为方差。收益不跨午休和隔夜拼接，下一交易区间的标签可以沿交易顺序跨这些边界。30分钟每天8段，输入含当前与前159段；10、60分钟分别为480、80段。',['模型指标与当前口径','固定81复现规范','次日全天预测']),
 ('共同性度量与预测信息','当前描述性共同性使用水平RV和含自身的市场算术平均；预测输入的市场通道使用平均log-RV，两者不能混同。10月1日说明提示原论文对数定义与当前水平口径不同，旧材料的作者对齐表述要按最新核查理解。LOO、去季节化以及水平与对数成对比较仍是待补对照。',['模型指标与当前口径','原论文结论支持度','最新改进与敏感性结果']),
 ('QLIKE、零值与市场增量','正目标QLIKE为 V/Vhat − log(V/Vhat) − 1；真实零目标下使用原始分数 V/Vhat + log(Vhat)。两者同键正目标的模型损失差可比，绝对水平不能混比。市场增量定义为Universal损失减Augmented损失，正值表示市场输入更好。必须一起报告共同键、股票权重、日期块区间和逐窗方向。',['模型指标与当前口径','共同样本评价协议','最新改进与敏感性结果']),
 ('冻结基线与后续口径修正','固定81基线采用全期选池、全样本截尾和原点及目标均非零的资格，含前视与条件样本限制。后续训练期截尾、origin-only零目标补评、训练期分位数偏移分别改变不同环节，结果不可混为同一正式协议。零目标补评复用冻结权重，不等于新训练协议完成。',['已确认的基线零值规则','最新改进与敏感性结果','代表性与异质性实验设计']),
]
bytitle={r['title']:r for r in rows}
for title,summary,related in TOPICS:
 rel=f'docs/知识库/03_方法/{title}.md'
 write(rel,frontmatter(title,'方法','主题导读')+f'# {title}\n\n{summary}\n\n## 来源与关联\n\n'+''.join('- '+link(bytitle[t]['card'],t)+'\n' for t in related)+'\n'+link('docs/知识库/03_方法/00_分类入口.md','方法入口')+' · '+link('00_知识库首页.md','首页')+'\n')

for cat,(folder,meaning) in CATEGORIES.items():
 text=frontmatter(cat+'入口',cat,'分类导航')+f'# {cat}：{meaning}\n\n'
 if cat=='结果':
  text+='先看「最新改进与敏感性结果」理解当前叙事，再查冻结基线数字。结果文档回答观察到什么，实验文档回答怎样取得证据。\n\n'
 elif cat=='实验':
  text+='这里放设计、运行与台账。9月的计划和状态有部分滞后，最新覆盖先查10月1日审阅手册；不能由“有代码”“首窗试产”推断全量完成。\n\n'
 elif cat=='方法':
  text+='先读下面的主题短笔记，再进入完整协议。基线规范与后来口径修正分别标识。\n\n## 主题短笔记\n\n'+''.join('- '+link(f'docs/知识库/03_方法/{t}.md',t)+'\n' for t,_,_ in TOPICS)+'\n'
 elif cat=='历史':
  text+='只作溯源。这里的实验结果或资源测量不能直接替代当前固定81基线。旧写作稿仍在写作分类，标为旧稿。\n\n'
 text+='## 文档导读\n\n| 导读 | 用途／版本 | 阅读目的 |\n|---|---|---|\n'
 for r in rows:
  if r['category']==cat:
   # Markdown 表格内转义 wikilink 的分隔符。
   text+='| '+link(r['card'],r['title']).replace('|','\\|')+f' | {r["status"]} | {r["summary"]} |\n'
 text+='\n'+link('00_知识库首页.md','返回知识库首页')+'\n'
 write(f'docs/知识库/{folder}/00_分类入口.md',text)

home=frontmatter('论文知识库首页','导航','阅读入口')+'''# 论文知识库

A 股日内 RV：共同信息的预测价值与适用边界。

## 今天只读三篇

'''+''.join(f'{i}. '+link(bytitle[t]['card'],t)+'：'+desc+'\n' for i,(t,desc) in enumerate([
 ('模型指标与当前口径','理解研究问题、模型和指标'),('最新改进与敏感性结果','理解目前能说什么及其限制'),('最新开题报告','查看已经整理成论文的表达')],1))+'''
## 按你要解决的问题阅读

| 我现在想知道 | 入口 |
|---|---|
'''+''.join('| '+meaning+' | '+link(f'docs/知识库/{folder}/00_分类入口.md',cat).replace('|','\\|')+' |\n' for cat,(folder,meaning) in CATEGORIES.items() if cat!='导航')+'''
## 当前证据，先记住这些

- 固定81股是高流动性、长期覆盖样本，不能代表所有A股；原基线选池与截尾使用全样本信息。
- 30分钟冻结基线LSTM市场增量为 +0.001726，5日日期块95%区间 [−0.000510, +0.003698]，五窗有两窗为负。
- 在完整评估资格、696,861个原始可评分键上，旧偏移市场增量 +0.001631；训练期分位数偏移后 +0.000271，两个区间均跨零。偏移变更属于看过测试结果后的探索性敏感性。
- 88股历史池目前只完成首窗OLS，不能说已验证五窗LSTM；LOO与去季节化共同性、透明季节性基准仍需补。

依据：'''+link(bytitle['模型指标与当前口径']['card'],'10月1日模型指标说明')+'、'+link(bytitle['最新改进与敏感性结果']['card'],'改进结果报告')+'''

## 建议阅读路线

- **写开题**：方法主题 → 最新改进结果 → 最新开题报告 → 文献查漏。
- **核对数字**：结果入口 → 具体频率／任务 → 原报告 → 图表和CSV。
- **安排实验**：最新审阅手册 → 改进实验设计 → 模型指标说明的下一步；对照最新结果判断哪些已经完成。
- **检查实现**：审计与资产入口 → 固定81规范 → 模型来源 → 执行和验收。

'''+link('docs/知识库/00_导航/使用与维护.md','打开方式、分类规则与维护')+' · '+link('docs/知识库/00_导航/全部文档分类.md','全部原文分类清单')+'\n'
write('00_知识库首页.md',home)
usage=frontmatter('使用与维护','导航','使用说明')+'''# 使用与维护

## 打开知识库

在Obsidian选择「打开文件夹作为仓库」，选择整个 `论文candidate` 项目目录，然后打开根目录的 `00_知识库首页.md`。项目根目录是仓库边界；不要只打开docs或知识库子目录，因为原文引用的图表和真实报告位于artifacts。

本库使用原生双向链接、属性、标签和搜索，不依赖第三方插件。以导读卡和分类入口为日常阅读起点；原文和实验资产继续保留原路径。图谱可用 `path:"docs/知识库"` 限定导读区，避免代码参考目录中的Markdown干扰。

## 分类规则

- **结果**：已经观察到的指标、对照、置信区间和图表。
- **实验**：研究设计、运行安排、执行记录、覆盖矩阵及模型单元清单。
- **方法**：数据、信息集、模型、标签、训练和评价定义。
- **文献**：外部研究、综述、查漏和研究定位。
- **论文写作**：开题报告与答辩源文件。
- **审计与资产**：证据、实现核对、评审和文件盘点。
- **历史**：已替代方案及冻结早期快照。

混合文档按主要用途归类，在导读说明次要用途。分类与状态分开：实验记录可能已经完成，结果也可能只是试产或探索性分析。`current`目录名不保证所有段落都是最新。

## 搜索例子

```text
path:"docs/知识库/01_结果"
tag:#分类/方法
path:"docs/知识库" "探索性"
path:"docs/知识库" "零目标"
```

打开右侧反向链接面板，可从方法或结果看到哪些导读卡引用了它。默认保留原文正文，避免更改报告生成脚本使用的文件路径和内容。

## 更新方式

新增或修订来源后，修改 `scripts/build_obsidian_knowledge_base.py` 中的人工分类条目和摘要，再运行：

```bash
python3 scripts/build_obsidian_knowledge_base.py
```

脚本会覆盖其生成的导读卡、主题短笔记、分类入口和首页。因此个人读书笔记请放到 `docs/知识库/我的笔记/`，不要直接改生成卡片。脚本会拒绝遗漏任何docs原文Markdown，并记录分类清单JSON。它不重新验收模型或重跑评分；摘要中的数字必须人工对照来源更新。

原有文档的外部网页链接照常使用；仓库外的本地论文属于外部资料，需通过原路径或系统文件链接访问。机器可读CSV、JSON和Parquet保留在原位置，未转换成笔记正文。
'''
write('docs/知识库/00_导航/使用与维护.md',usage)
listing=frontmatter('全部文档分类','导航','分类清单')+'# 全部文档分类\n\n逐篇分类包含Markdown、频率报告符号链接及写作配套清单。源文档不移动，下面链接先进入导读卡。\n\n| 原路径 | 分类 | 用途／版本 | 导读 |\n|---|---|---|---|\n'
for r in rows:
 listing+=f'| `{r["source"]}` | {r["category"]} | {r["status"]} | '+link(r['card'],r['title']).replace('|','\\|')+' |\n'
write('docs/知识库/00_导航/全部文档分类.md',listing)
write('docs/知识库/00_导航/分类清单.json',json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
originals={p.relative_to(ROOT).as_posix() for p in (ROOT/'docs').rglob('*.md') if not p.is_relative_to(KB)}
missing=originals-{r['source'] for r in rows}
if missing: raise ValueError(f'未分类原文: {sorted(missing)}')
config=ROOT/'.obsidian/app.json';config.parent.mkdir(exist_ok=True)
if not config.exists():config.write_text('{}\n')
print(json.dumps({'classified_sources':len(rows),'markdown_sources':len(originals),'topic_notes':len(TOPICS),'categories':{c:sum(r['category']==c for r in rows) for c in CATEGORIES}},ensure_ascii=False,indent=2))
