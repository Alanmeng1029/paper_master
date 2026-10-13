#!/usr/bin/env bash
set -euo pipefail
TASK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$TASK_DIR"
python3 build_report.py
python3 build_slides.py
mkdir -p build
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
for TASK_DOC in 开题报告 开题汇报; do
  if [[ -n "$TASK_TEX_BIN" ]]; then
    "$TASK_TEX_BIN" --keep-logs --outdir build "$TASK_DOC.tex"
  elif command -v xelatex >/dev/null 2>&1; then
    xelatex -interaction=nonstopmode -halt-on-error -output-directory=build "$TASK_DOC.tex"
    xelatex -interaction=nonstopmode -halt-on-error -output-directory=build "$TASK_DOC.tex"
  else
    printf '%s\n' 'No existing Tectonic or XeLaTeX found. Open the TeX source in the Codex LaTeX editor.' >&2
    exit 1
  fi
  python3 - "$TASK_DOC" <<'PY_COPY'
from pathlib import Path
import os, sys
name = sys.argv[1]
source = Path('build') / (name + '.pdf')
output = Path(name + '.pdf')
temporary = output.with_name(output.name + '.new')
temporary.write_bytes(source.read_bytes())
os.replace(temporary, output)
PY_COPY
done
