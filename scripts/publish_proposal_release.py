"""Publish the reviewed 35-page proposal after validating build and evidence.

Requires pypdfium2. Does not compile, fit models, or change experimental data.
"""
from pathlib import Path
import hashlib
import json
import os
import re

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'output/开题报告'
RELEASE = ROOT / 'docs/paper_results/releases/2026-10-13'
FINAL = ROOT / 'output/final'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_write(path, data):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(data)
    os.replace(temporary, path)


def main():
    import pypdfium2 as pdfium

    source = WORK / 'build/开题汇报.pdf'
    tex = WORK / '开题汇报.tex'
    assert tex.read_text().count(r'\begin{frame}') == 35, 'Unexpected slide structure'
    log = (WORK / 'build/开题汇报.log').read_text()
    assert 'Overfull' not in log, 'Resolve LaTeX overflow before publishing'
    assert 'Output written on' in log, 'Incomplete LaTeX build'
    with pdfium.PdfDocument(source) as document:
        assert len(document) == 35, 'Unexpected PDF page count'
        texts = []
        for page in document:
            text_page = page.get_textpage()
            texts.append(text_page.get_text_range())
            text_page.close()
            page.close()
        text = ''.join(texts)
    assert not re.search(r'备份|参照开题报告|先补|待完成|45\s*项拟合', text), 'Internal draft text in PDF'
    evidence = json.loads((RELEASE / 'manifest.json').read_text())
    for key, info in evidence.items():
        assert sha(RELEASE / info['file']) == info['sha256'], f'Evidence changed: {key}'
    graphics = re.findall(r'\{(figures/[^}]+)\}', tex.read_text())
    paths = [tex, WORK / '开题汇报_完整内容稿.md',
             WORK / '开题汇报_逐页口述稿与结果解释.md',
             WORK / 'build_slides.py', WORK / 'build_question_results.py',
             WORK / 'question_results_frames.tex', WORK / 'main_results_frames.tex',
             WORK / 'complete_model_table.md', RELEASE / 'manifest.json']
    paths += [WORK / graphic for graphic in graphics]
    paths += [RELEASE / info['file'] for info in evidence.values()]
    paths += sorted((WORK / 'theme/SimplePlus').glob('*.sty'))
    manifest = {
        'release': '2026-10-13', 'title': 'A股已实现波动率的日内共同性与预测研究',
        'pages': 35, 'format': 'Beamer PDF', 'pdf': '开题汇报.pdf',
        'sha256': sha(source), 'evidence_manifest': str((RELEASE / 'manifest.json').relative_to(ROOT)),
        'source_sha256': {str(path.relative_to(ROOT)): sha(path) for path in paths},
        'checks': {'page_count': 35, 'latex_overflow': False, 'evidence_hashes': len(evidence),
                   'internal_draft_text': False},
    }
    FINAL.mkdir(exist_ok=True)
    atomic_write(FINAL / '开题汇报.pdf', source.read_bytes())
    atomic_write(WORK / '开题汇报.pdf', source.read_bytes())
    atomic_write(FINAL / 'manifest.json', (json.dumps(manifest, ensure_ascii=False, indent=2) + '\n').encode())
    assert sha(FINAL / '开题汇报.pdf') == sha(source)
    print(f'Published {FINAL / "开题汇报.pdf"}: 35 pages, SHA-256 {manifest["sha256"]}')


if __name__ == '__main__':
    main()
