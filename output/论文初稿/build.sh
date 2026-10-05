#!/usr/bin/env bash
set -euo pipefail
TASK_DOC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK_PROJECT_DIR="$(cd "$TASK_DOC_DIR/../.." && pwd)"
cd "$TASK_PROJECT_DIR"
PYTHONPATH=src .venv-research/bin/python scripts/build_thesis_empirical_assets.py
mkdir -p "$TASK_DOC_DIR/build"
if command -v tectonic >/dev/null 2>&1; then
  TASK_TEX_BIN="$(command -v tectonic)"
elif [[ -x /Applications/ChatGPT.app/Contents/Resources/tectonic/tectonic ]]; then
  TASK_TEX_BIN=/Applications/ChatGPT.app/Contents/Resources/tectonic/tectonic
  if [[ -z "${TECTONIC_CACHE_DIR:-}" && -d "$HOME/Library/Application Support/ChatGPT/latex/tectonic" ]]; then
    export TECTONIC_CACHE_DIR="$HOME/Library/Application Support/ChatGPT/latex/tectonic"
  fi
else
  TASK_TEX_BIN=""
fi
if [[ -n "$TASK_TEX_BIN" ]]; then
  "$TASK_TEX_BIN" --keep-logs --outdir "$TASK_DOC_DIR/build" "$TASK_DOC_DIR/论文初稿.tex"
elif command -v xelatex >/dev/null 2>&1; then
  xelatex -interaction=nonstopmode -halt-on-error -output-directory="$TASK_DOC_DIR/build" "$TASK_DOC_DIR/论文初稿.tex"
  xelatex -interaction=nonstopmode -halt-on-error -output-directory="$TASK_DOC_DIR/build" "$TASK_DOC_DIR/论文初稿.tex"
else
  printf '%s\n' '请在Codex内置LaTeX编辑器打开论文初稿.tex编译；不需要安装插件。' >&2
  exit 1
fi
cp "$TASK_DOC_DIR/build/论文初稿.pdf" "$TASK_DOC_DIR/论文初稿.pdf"
