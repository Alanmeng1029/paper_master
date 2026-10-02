# 开题报告与开题汇报

当前版本：2026-10-02，用户选定 **SimplePlus**。开题汇报22页、16:9，保留主题原版默认颜色、标题线、页码与封面布局，适配中文字体。正文覆盖书面报告全部小节；结尾三页展示已完成实验。

## 主要文件

- [开题汇报.pdf](开题汇报.pdf)：22页正式汇报，已编译并逐页检查。
- [开题汇报.tex](开题汇报.tex)：完整可编辑LaTeX；主题代码直接内嵌，图表来自`figures/`。
- [开题汇报_完整内容稿.md](开题汇报_完整内容稿.md)：内容源稿、章节覆盖表、结果来源。
- [开题报告.md](开题报告.md)：书面报告内容依据；对应`开题报告.tex`和6页`开题报告.pdf`。
- `build_slides.py`：用Pandoc转换文字与公式，生成22页SimplePlus汇报；结果页面取自`results_frames.tex`。
- `build_results.py`：从已完成实验CSV重绘结果图，更新内容稿结果部分及`results_frames.tex`；不训练模型。
- `theme/SimplePlus/`：未经修改的上游主题文件、许可及版本记录。
- `figures/`：3张结果图的PNG和矢量PDF、输入文件哈希。
- `build/`：编译日志与逐页检查图。旧样式TeX备份为`build/开题汇报_旧样式.tex`。

## 内容与建议时长

| 页 | 内容 | 建议时长 |
|---|---|---|
| 1 | 标题 | 0:20 |
| 2–5 | 选题来源、研究现状、研究意义 | 2:40 |
| 6–15 | 研究问题、数据、设计、模型、评价与可行性 | 8:00 |
| 16–17 | 完整10条参考文献及支撑关系 | 0:40 |
| 18–19 | 工作计划、论文结构与预期成果 | 1:20 |
| 20–22 | 总体增量、五窗口、流动性图表 | 2:00 |

合计15分钟，是演练目标；参考文献不逐条朗读。学生和导师仍保留“待填”。计划日期以学院通知为准。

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

结果图重绘需Matplotlib及本机STHeiti字体，本次使用现有Anaconda Python。运行`build_results.py`后，再运行`build.sh`使结果页面同步进入汇报。检查脚本`render_slides.py`依赖pypdfium2和Pillow。

## 数据与模板来源

结果统一使用固定81股、1,081日、696,861个原始可观测目标键，包含883个补评零目标。使用现有5日日期块区间，未重新估计或重跑研究实验。分组与目标偏移为探索性分析。详细原始来源见内容稿末尾和`figures/sources.json`。

主题：[SimplePlus原版仓库](https://github.com/pm25/SimplePlus-BeamerTheme)，固定提交`d4134a7659515d1842e599b33aa84a82e39197d2`，Unlicense。主题核心代码保持原样；项目层仅作中文字体、16:9、表格宽度、正文/文献字号及图表适配。不是旧版自定义配色。
