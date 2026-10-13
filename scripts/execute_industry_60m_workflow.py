"""Finish all authorized 60m fits, then audited and cross-horizon reports.

Run after pilot acceptance. Stop on any failed stage and preserve every artifact.
"""
import json
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from intraday_volatility.io import atomic_json
from intraday_volatility.industry_core import digest


def main():
    project=Path(__file__).resolve().parent.parent
    root=project/'artifacts/research_v3_author/industry_core_60m_frozen_v1'
    status=root/'workflow.json'
    legacy_lock=(root.parent/'industry_core_frozen_v1/training.lock').open('a')
    fcntl.flock(legacy_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stages=[('full_training',['scripts/run_industry_60m.py','--phase','full']),
            ('60m_audit',['scripts/report_industry_existing_robustness.py','--task','60m']),
            ('cross_horizon',['scripts/report_industry_cross_horizon.py'])]
    sources={str(project/s):digest(project/s) for _,args in stages for s in args if s.endswith('.py')}
    sources[str(Path(__file__).resolve())]=digest(Path(__file__).resolve())
    completed=[];env=os.environ.copy();env['MPLCONFIGDIR']='/tmp/industry60-mpl';env['OPENBLAS_NUM_THREADS']='4'
    for name,args in stages:
        atomic_json({'status':'running','stage':name,'completed':completed,'source_hashes':sources},status)
        print({'stage':name,'status':'running'},flush=True)
        result=subprocess.run([sys.executable,*args],cwd=project,env=env)
        if result.returncode:
            atomic_json({'status':'failed','stage':name,'completed':completed,'exit_code':result.returncode,'source_hashes':sources},status)
            raise SystemExit(result.returncode)
        completed.append(name)
    for path,value in sources.items():
        if digest(path)!=value:raise ValueError('workflow source changed while running')
    atomic_json({'status':'complete','completed':completed,'source_hashes':sources,'next_action':'Review all 60m and cross-horizon evidence before revising scientific conclusions.'},status)
    print({'status':'complete','completed':completed},flush=True)

if __name__=='__main__':main()
