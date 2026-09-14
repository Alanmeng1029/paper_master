"""Serial continuation of the approved fixed81 10-minute baseline.

Runs existing producers and validators unchanged, stopping on the first failure.
Status and individual logs live in artifacts/research_v3_author/production_20260914.
"""
from pathlib import Path
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
OUT = ROOT / 'artifacts/research_v3_author/production_20260914'
OUT.mkdir(parents=True, exist_ok=True)
lock = (OUT / 'queue.lock').open('w')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
env = dict(os.environ, PYTHONPATH=str(ROOT/'src'), PYTHONUNBUFFERED='1',
           POLARS_MAX_THREADS='4', OPENBLAS_NUM_THREADS='4', OMP_NUM_THREADS='4',
           MPLCONFIGDIR='/tmp/paper-mpl-cache', XDG_CACHE_HOME='/tmp/paper-font-cache',
           MKL_NUM_THREADS='4', VECLIB_MAXIMUM_THREADS='4', RAYON_NUM_THREADS='4')
state = {'started_at': datetime.now().astimezone().isoformat(), 'pid': os.getpid(),
         'status': 'running', 'completed': [], 'current': None}
def status():
    state['updated_at'] = datetime.now().astimezone().isoformat()
    tmp = OUT/'status.tmp'
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(OUT/'status.json')
def run(name, args, executable=None):
    state['current'] = name
    status()
    print(name, flush=True)
    with (OUT/f'{name}.log').open('a') as log:
        subprocess.run([executable or sys.executable, *args], env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    state['completed'].append(name)
    status()
def wait_for_existing():
    while True:
        listing = subprocess.check_output(['ps','-axo','pid=,command='], text=True)
        active = [line.strip() for line in listing.splitlines()
                  if any('scripts/'+name in line for name in
                         ['train_fixed81_linear.py','train_fixed81_lasso.py','train_fixed81_mlp.py',
                          'validate_fixed81_linear.py','validate_fixed81_mlp.py','compare_fixed81_results.py'])
                  and 'python' in line and '/bin/zsh' not in line]
        if not active:
            state['status']='running'; state.pop('waiting_for',None); status(); return
        state['status']='waiting_existing_experiments'; state['waiting_for']=active; status()
        time.sleep(30)
try:
    wait_for_existing()
    for model, scheme in [('ols','augmented'), ('har','single'), ('har','universal'),
                          ('har','augmented'), ('lasso','single'), ('lasso','universal'),
                          ('mlp','universal'), ('mlp','augmented')]:
        wait_for_existing()
        folder = 'experiments_fixed81_zero_filtered_mps' if model=='mlp' else 'experiments_fixed81_zero_filtered'
        dest = Path('artifacts/research_v3_author')/folder/'horizon=10'/f'model={model}'/f'scheme={scheme}'
        name = f'{model}_{scheme}'
        if not (dest/'manifest.json').exists():
            producer = 'linear' if model in ('ols','har') else model
            args = [f'scripts/train_fixed81_{producer}.py', '--horizon','10','--scheme',scheme]
            if producer=='linear': args += ['--model',model]
            elif dest.exists(): args += ['--resume']
            run('train_'+name, args)
        validator = 'mlp' if model=='mlp' else 'linear'
        run('validate_'+name, [f'scripts/validate_fixed81_{validator}.py',str(dest)])
    run('compare_10m', ['scripts/compare_fixed81_results.py','--horizon','10'])
    run('correct_slot_commonality', ['scripts/correct_fixed81_slot_commonality.py'])
    run('render_slot_commonality', ['scripts/render_fixed81_slot_commonality.py'],
        executable='/Users/alanmxy/anaconda3/envs/ml311/bin/python')
    state['status']='complete'; state['current']=None; status()
except BaseException as exc:
    state['status']='failed'; state['error']=repr(exc); status()
    raise
