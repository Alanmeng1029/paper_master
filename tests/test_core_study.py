from pathlib import Path
import json
from collections import Counter

import pytest

from intraday_volatility import core_study as core
from intraday_volatility.postdefense_report import comparison_specs


def test_core_matrix_and_original_multiplicity_are_preserved():
    jobs=core.core_queue()
    assert len(jobs)==80
    assert set(j['model'] for j in jobs)=={'ols','xgboost','lstm','attention'}
    assert all(v==8 for v in Counter((j['horizon'],j['window']) for j in jobs).values())
    allowed={tuple(j[k] for k in ('pool','horizon','model','scheme')) for j in jobs}
    specs=[s for s in comparison_specs() if all(tuple(t[:4]) in allowed for t in s['terms'])]
    assert Counter(s['family'] for s in specs)=={'P2':6,'P5':6}
    assert Counter(s['family'] for s in comparison_specs())['P5']==18


def test_core_dry_run_does_not_create_outputs(tmp_path,capsys):
    root=tmp_path/'absent'
    core.main(['--phase','all','--root',str(root),'--dry-run'])
    assert not root.exists()
    assert json.loads(capsys.readouterr().out)['remaining']==80


def test_core_gate_needs_all_eight_cells(tmp_path,monkeypatch):
    calls=[]
    def verify(root,j,reference=None):
        calls.append(j)
        raise ValueError('missing matching prediction')
    monkeypatch.setattr(core,'verify_job',verify)
    with pytest.raises(ValueError,match='missing matching'):core.first_gate(tmp_path,60)
    assert len(calls)==1
    assert not (core.output(tmp_path)/'horizon=60_first_window_gate.json').exists()


def test_partial_core_cannot_pass_coverage(tmp_path):
    assert len(core.coverage(tmp_path))==80
    with pytest.raises(ValueError,match='all 80'):core.coverage(tmp_path,True)


def test_partial_report_never_claims_core_or_original_complete(tmp_path,monkeypatch):
    monkeypatch.setattr(core,'check',lambda root:None)
    monkeypatch.setattr(core,'coverage',lambda root:[dict(status='pending') for _ in range(80)])
    core.output(tmp_path).mkdir();(tmp_path/'freeze.json').write_text('{}')
    core.report(tmp_path)
    acceptance=json.loads((core.output(tmp_path)/'acceptance.json').read_text())
    assert acceptance['status']=='incomplete' and acceptance['completed']==0
    assert acceptance['original_330_complete'] is False
