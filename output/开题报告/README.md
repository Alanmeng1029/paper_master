# 开题材料工作区

论文题目：**《A股已实现波动率的日内共同性与预测研究》**。

当前最终交付：**2026-10-13，35页**。研究主线为原论文框架在A股的迁移，随后呈现行业信息和模型结构拓展。

- [最终汇报PDF](../final/开题汇报.pdf)与[发布清单](../final/manifest.json)。
- [完整内容稿](开题汇报_完整内容稿.md)：前19页人工编辑，后16页由结果脚本生成。
- [可编辑LaTeX](开题汇报.tex)：生成产物，直接编辑后会被构建覆盖。
- [逐页口述稿与结果解释](开题汇报_逐页口述稿与结果解释.md)：答辩解释材料。
- [冻结结果快照](../../docs/paper_results/releases/2026-10-13/README.md)：13份汇总结果及来源校验。

## 构建与发布

环境需要Python、matplotlib、numpy、pypdfium2（发布检查）、pandoc、XeLaTeX及中文字体（绘图默认macOS STHeiti Light；LaTeX使用Fandol）。下面的命令仅重新绘图与排版，不训练模型。

```bash
python output/开题报告/build_question_results.py --render-charts
python output/开题报告/build_slides.py
cd output/开题报告
xelatex -interaction=nonstopmode -halt-on-error -output-directory=build 开题汇报.tex
xelatex -interaction=nonstopmode -halt-on-error -output-directory=build 开题汇报.tex
cd ../..
python scripts/publish_proposal_release.py
```

发布脚本检查35页结构、所有结果来源哈希及排版溢出，原子更新最终PDF与发布清单。`build.sh`还构建书面报告；它不自动更新最终发布目录。

## 目录职责

- `build_question_results.py`、`question_results_frames.tex`：当前结果页生成链。
- `complete_model_table.md`、`main_results_frames.tex`：完整模型表的Markdown及LaTeX素材。
- `figures/g_*.png`：正文使用的13张图，纳入版本控制；同名PDF为本地导出图。
- `theme/`：保留上游SimplePlus主题及来源。
- `build/`：编译中间产物、验收记录与预览图，不纳入Git。
- `build_results.py`、`build_main_results.py`、`results_frames.tex`：历史结果页生成工具，不属于当前构建入口。

书面[开题报告](开题报告.md)和[论文初稿](../论文初稿/README.md)属于独立写作稿，不能视为与最新汇报逐页同步的最终版本。旧交付PDF存于[本地历史归档](../archive/README.md)，整理前入口留存于[文档历史](../../docs/history/proposal/开题材料入口_整理前_2026-10-13.md)。
