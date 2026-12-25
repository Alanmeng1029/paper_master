"""Independent v3 coordinator: retain validated neural mapping; disk-pack trees."""
import argparse
import json
from pathlib import Path
import shutil
import time

from . import core_study as core
from .postdefense import BASE,PROJECT,read_freeze,digest,verify_hashes,job_name
from .full_study import verify_job
from .memory_study import preserve_source_training_costs
from .io import atomic_json

DEFAULT=BASE/'postdefense_core80_mem_v3'


def initialize(parent,root,resume=False):
    parent,root=Path(parent).resolve(),Path(root).resolve()
    payload=json.loads(json.dumps(read_freeze(parent)));core.check(parent)
    proof_path=parent/'core_study_v1/proposals/tree_equivalence.json'
    proof=json.loads(proof_path.read_text())
    if proof['status']!='passed' or proof['parent_freeze_hash']!=digest(parent/'freeze.json'):
        raise ValueError('real-data tree equivalence required')
    verify_hashes(proof['source_hashes'])
    sources=[Path(__file__),PROJECT/'scripts/run_postdefense_memory_tree_study.py',proof_path,
             PROJECT/'src/intraday_volatility/memory_tree.py',PROJECT/'src/intraday_volatility/memory_tree_worker.py']
    payload['execution_variant'].update(coordinator_revision='disk_tree_v3',parent_root=str(parent),
        parent_freeze_hash=digest(parent/'freeze.json'),tree='one float32 disk matrix; identical selection/refit using original new_model',
        approval='Continuation of user-approved equivalent memory optimization; 8 GiB retained')
    payload['hashes'].update({str(p):digest(p) for p in sources})
    payload['hashes'][str(parent/'freeze.json')]=digest(parent/'freeze.json')
    root.mkdir(parents=True,exist_ok=True);target=root/'freeze.json'
    if target.exists():
        if not resume or json.loads(target.read_text())!=payload:raise ValueError('v3 freeze differs')
    else:atomic_json(payload,target)
    if not (root/'inputs').exists():(root/'inputs').symlink_to(parent/'inputs',target_is_directory=True)
    shutil.copy2(parent/'input_validation.json',root/'input_validation.json')
    bridges=[]
    for job in core.core_queue():
        source=parent/'runs'/job_name(job)
        if not (source/'complete.json').exists():continue
        meta,_=verify_job(parent,job)
        destination=root/'runs'/job_name(job)
        if (destination/'complete.json').exists():
            verify_job(root,job);continue
        start=time.perf_counter();shutil.copytree(source,destination,dirs_exist_ok=True)
        prior=source/'bridge_provenance.json'
        cost=json.loads(prior.read_text())['original_job_seconds'] if prior.exists() else meta['seconds']
        provenance=dict(source_root=str(parent),source_complete_hash=digest(source/'complete.json'),source_identity=meta['identity'],
                        original_job_seconds=cost,reuse_checks=['source and output hashes','all prediction keys and labels','same model/input/budget',
                        'source resource cap passed','source full checkpoint replay passed'])
        atomic_json(provenance,destination/'bridge_provenance.json')
        meta['identity']=dict(job=job,freeze_hash=digest(target),input_validation_hash=digest(root/'input_validation.json'))
        meta.update(reused=True,seconds=time.perf_counter()-start)
        meta['hashes']['bridge_provenance.json']=digest(destination/'bridge_provenance.json')
        atomic_json(meta,destination/'complete.json');verify_job(root,job)
        bridges.append(dict(job=job_name(job),source_complete_hash=digest(source/'complete.json')))
    out=core.output(root);out.mkdir(exist_ok=True)
    atomic_json(dict(parent=str(parent),bridged=bridges,scope=80),out/'bridge_manifest.json')
    core.freeze(root,resume)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',required=True,choices=['initialize','all','run','analyze','benchmark','report'])
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--parent',type=Path,default=BASE/'postdefense_core80_mem_v2')
    p.add_argument('--resume',action='store_true');a=p.parse_args(argv)
    if a.phase=='initialize':initialize(a.parent,a.root,a.resume);return
    frozen=read_freeze(a.root)
    if frozen.get('execution_variant',{}).get('coordinator_revision')!='disk_tree_v3':raise ValueError('wrong tree revision')
    original=core.monitored_process
    def dispatch(command,*args,**kwargs):
        command=list(command)
        if command[1:3]==['-m','intraday_volatility.postdefense_train']:
            job=json.loads(command[command.index('--job')+1])
            command[2]='intraday_volatility.memory_tree_worker' if job['model']=='xgboost' else 'intraday_volatility.memory_variant'
        return original(command,*args,**kwargs)
    core.monitored_process=dispatch
    for phase in (('run','analyze','benchmark','report') if a.phase=='all' else [a.phase]):
        core.main(['--phase',phase,'--root',str(a.root),*(['--resume'] if a.resume else [])])
        if phase=='analyze':preserve_source_training_costs(a.root)


if __name__=='__main__':main()
