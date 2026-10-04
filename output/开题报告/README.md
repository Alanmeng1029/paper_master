# 开题报告与开题汇报

当前版本：2026-10-02，用户选定 **SimplePlus**。开题汇报24页、16:9，保留主题原版默认颜色、标题线、页码与封面布局，适配中文字体。正文覆盖书面报告全部小节；结尾四页展示已完成实验。

## 主要文件

- [开题汇报.pdf](开题汇报.pdf)：24页正式汇报，已编译并逐页检查。
- [开题汇报.tex](开题汇报.tex)：完整可编辑LaTeX；主题代码直接内嵌，图表来自`figures/`。
- [开题汇报_完整内容稿.md](开题汇报_完整内容稿.md)：内容源稿、章节覆盖表、结果来源。
- [开题报告.md](开题报告.md)：书面报告内容依据；对应`开题报告.tex`和8页`开题报告.pdf`。
- `build_slides.py`：用Pandoc转换文字与公式，生成24页SimplePlus汇报；结果页面取自`main_results_frames.tex`。
- `build_results.py`：从已完成实验CSV重绘结果图，更新独立审计补充稿及`results_frames.tex`，不覆盖主汇报；不训练模型。
- `theme/SimplePlus/`：未经修改的上游主题文件、许可及版本记录。
- `figures/`：4张主结果图及3张审计图的PNG和矢量PDF、输入文件哈希。
- `build/`：编译日志与逐页检查图。旧样式TeX备份为`build/开题汇报_旧样式.tex`。

## 内容与建议时长

| 页 | 内容 | 建议时长 |
|---|---|---|
| 1 | 标题 | 0:20 |
| 2–5 | 选题来源、研究现状、研究意义 | 2:40 |
| 6–16 | 研究问题、数据、设计、模型、评价与可行性 | 8:00 |
| 17–18 | 完整11条参考文献及支撑关系 | 0:40 |
| 19–20 | 工作计划、论文结构与预期成果 | 1:20 |
| 21–24 | 区间主表、次日预测、时段消融、行业比较 | 2:00 |

合计15分钟，是演练目标；参考文献不逐条朗读。汇报人：孟祥源；导师：郑明。计划日期以学院通知为准。

## 编辑与编译

修改内容稿后，在本目录运行：

```bash
bash build.sh
```

该命令重新生成两份TeX，再用现有Tectonic或XeLaTeX编译。`build_slides.py`依赖已安装的Pandoc。若直接编辑`开题汇报.tex`，请直接用LaTeX引擎编译；运行`build.sh`会按内容稿重新生成TeX，覆盖直接修改。

只编译当前TeX（本机已有环境）：

```bash
TECTONIC_CACHE_DIR="$HOME/Library/Application Support/ChatGPT/latex/tectonic" /Applications/ChatGPT.app/Contents/Resources/tectonic/tectonic --keep-logs --outdir build 开题汇报.tex
cp build/开题汇报.pdf 开题汇报.pdf
```

VS Code应打开本目录或仓库目录，使用本地XeLaTeX/Tectonic编译，保留`figures/`目录。Codex独立源文件编译器不携带外部图片，本稿须用本地编译流程；已导出的PDF可直接预览。

结果图重绘需Matplotlib及本机STHeiti字体，本次使用现有Anaconda Python。`build_results.py`生成审计补充，主汇报使用`build_main_results.py`。检查脚本`render_slides.py`依赖pypdfium2和Pillow。

## 数据与模板来源

主结果按任务保留冻结协议：下一30分钟81股696,314键；次日81股87,388键；行业69股592,783键。各页注明样本与损失定义，不混比不同总体。此前696,861键零目标补评图仅作为审计补充。没有重跑研究实验。

`build_main_results.py`从已完成任务的汇总CSV/JSON生成四页主结果，快照保存在`figures/data/`；运行后再运行`build.sh`。详细结果解释、来源差异、已完成与拟做贡献见[结果解释与贡献定位.md](结果解释与贡献定位.md)。

主题：[SimplePlus原版仓库](https://github.com/pm25/SimplePlus-BeamerTheme)，固定提交`d4134a7659515d1842e599b33aa84a82e39197d2`，Unlicense。主题核心代码保持原样；项目层仅作中文字体、16:9、表格宽度、正文/文献字号及图表适配。不是旧版自定义配色。

2026-10-04补强导师意见回应：报告2.2、2.3及新增2.6节；汇报第7、15、16页，仍为24页。

2026-10-04恢复：以最新24页完整内容稿重新生成汇报，保留第7、15、16页导师意见回应，恢复双任务、行业扩展和末四页主结果；封面姓名同步到生成脚本。恢复前文件保存在`build/恢复前备份_20261004_123412/`。日常内容修改请同步至完整内容稿，封面修改请同步至`build_slides.py`，避免重建时丢失直接TeX编辑。
