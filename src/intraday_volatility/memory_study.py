"""Version bridge and explicit worker dispatch for the approved memory variant."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
import polars as pl

from . import core_study as core
from .postdefense import BASE,PROJECT,read_freeze,digest,verify_hashes,job_name
from .full_study import verify_job
from .io import atomic_json


def failed_spec_equivalence_gate(root,job):
    frozen=read_freeze(root)
    parent=Path(frozen['execution_variant']['parent_root'])
    source=parent/'core_study_v1/resource_failures'/job_name(job)
    if not (source/'complete.json').exists():return
    from .postdefense_train import checked_predictions
    destination=Path(root)/'runs'/job_name(job)
    a=checked_predictions(pl.read_parquet(source/'predictions.parquet'))
    b=checked_predictions(pl.read_parquet(destination/'predictions.parquet'),a)
    np.testing.assert_allclose(a['prediction_log_rv'],b['prediction_log_rv'],rtol=1e-6,atol=1e-6)
    with np.load(source/'checkpoints/normalization.npz') as old,np.load(destination/'checkpoints/normalization.npz') as new:
        for key in old.files:np.testing.assert_array_equal(old[key],new[key])
    metadata=json.loads((destination/'complete.json').read_text())
    if metadata['peak_rss_bytes']>8*2**30:raise MemoryError('retried failed specification still exceeds 8GiB')
    out=core.output(root)/'validation';out.mkdir(exist_ok=True)
    atomic_json(dict(status='passed',job=job_name(job),rows=a.height,max_prediction_error=float(np.max(np.abs(a['prediction_log_rv'].to_numpy()-b['prediction_log_rv'].to_numpy()))),
        all_normalization_parameters_exact=True,old_peak_rss_bytes=json.loads((source/'complete.json').read_text())['peak_rss_bytes'],
        new_peak_rss_bytes=metadata['peak_rss_bytes'],source_prediction_hash=digest(source/'predictions.parquet'),
        new_prediction_hash=digest(destination/'predictions.parquet')),out/'failed_spec_equivalence.json')

DEFAULT=BASE/'postdefense_core80_mem_v2'


def preserve_source_training_costs(root):
    """Do not mistake checkpoint-copy time for the original training cost."""
    out=core.output(root);path=out/'analysis/training_resources.csv'
    if not path.exists():return
    rows=pl.read_csv(path).to_dicts()
    for row in rows:
        job=next(j for j in core.core_queue() if all(j[k]==row[k] for k in ('pool','horizon','model','scheme','window')))
        provenance=Path(root)/'runs'/job_name(job)/'bridge_provenance.json'
        row['reuse_verification_seconds']=None
        row['job_timing_origin']='current_memory_variant'
        if provenance.exists():
            source=json.loads(provenance.read_text())
            row['reuse_verification_seconds']=row['job_seconds']
            row['job_seconds']=source['original_job_seconds']
            row['job_timing_origin']='original_frozen_training_run'
    pl.DataFrame(rows,infer_schema_length=None).write_csv(path)
    marker=out/'analysis/manifest.json';meta=json.loads(marker.read_text())
    meta['hashes']['training_resources.csv']=digest(path)
    atomic_json(meta,marker)


def initialize(parent,root,resume=False):
    parent,root=Path(parent).resolve(),Path(root).resolve()
    old=read_freeze(parent);core.check(parent)
    proof_path=parent/'core_study_v1/proposals/memory_variant_validation.json'
    proof=json.loads(proof_path.read_text())
    if proof['status']!='passed' or proof['source_hash']!=digest(Path(__file__).with_name('memory_variant.py')):
        raise ValueError('matching real-input and MPS equivalence proof required')
    root.mkdir(parents=True,exist_ok=True)
    sources=[Path(__file__),Path(__file__).with_name('memory_variant.py'),PROJECT/'scripts/run_postdefense_memory_study.py',
             PROJECT/'scripts/validate_memory_variant.py',proof_path]
    payload=json.loads(json.dumps(old))
    payload['execution_variant']=dict(name='owned_mapping_mem_v2',parent_root=str(parent),parent_freeze_hash=digest(parent/'freeze.json'),
        approval='User selected a new equivalent memory-optimized version retaining 8 GiB',
        normalization='identical block arithmetic; close owned full map and reopen each block',
        tree='identical fit selection/refit; release unused selector and temporary arrays',rss_limit_gib=8)
    payload['hashes'].update({str(p):digest(p) for p in sources})
    payload['hashes'][str(parent/'freeze.json')]=digest(parent/'freeze.json')
    payload['hashes'][str(parent/'input_validation.json')]=digest(parent/'input_validation.json')
    target=root/'freeze.json'
    if target.exists():
        if not resume or json.loads(target.read_text())!=payload:raise ValueError('memory variant freeze differs')
    else:atomic_json(payload,target)
    if not (root/'inputs').exists():(root/'inputs').symlink_to(parent/'inputs',target_is_directory=True)
    shutil.copy2(parent/'input_validation.json',root/'input_validation.json')
    prior_bridge=root/'core_study_v1/bridge_manifest.json'
    bridges=json.loads(prior_bridge.read_text())['bridged'] if prior_bridge.exists() else []
    for job in core.core_queue():
        source=parent/'runs'/job_name(job)
        if not (source/'complete.json').exists():continue
        meta,_=verify_job(parent,job)
        destination=root/'runs'/job_name(job)
        if (destination/'complete.json').exists():continue
        start=time.perf_counter();shutil.copytree(source,destination,dirs_exist_ok=True)
        provenance=dict(source_root=str(parent),source_complete_hash=digest(source/'complete.json'),source_identity=meta['identity'],
            reuse_checks=['source/output hashes','complete prediction keys, labels and fixed81 membership','unchanged prediction/architecture code',
                         'same input hashes and hyperparameters','original full-row checkpoint replay passed'],
            original_job_seconds=meta['seconds'],allocation_variant_not_used_to_refit_this_checkpoint=True)
        atomic_json(provenance,destination/'bridge_provenance.json')
        meta['identity']=dict(job=job,freeze_hash=digest(target),input_validation_hash=digest(root/'input_validation.json'))
        meta['reused']=True;meta['seconds']=time.perf_counter()-start
        meta['hashes']['bridge_provenance.json']=digest(destination/'bridge_provenance.json')
        atomic_json(meta,destination/'complete.json');verify_job(root,job)
        bridges.append(dict(job=job_name(job),source_complete_hash=provenance['source_complete_hash']))
    out=core.output(root);out.mkdir(exist_ok=True)
    atomic_json(dict(parent=str(parent),new_root=str(root),bridged=bridges,unchanged_model_protocol=True),out/'bridge_manifest.json')
    core.freeze(root,resume=resume)
    (out/'MEMORY_VARIANT.md').write_text('# 等价内存优化版本\n\n本目录由独立freeze记录内存实现；模型、样本、标准化算术、seed42、batch及训练预算不变，8GiB门槛不变。已验收的结果以来源哈希和兼容记录复用，失败规格不导入。新规格通过显式memory_variant工作进程执行。\n\n内存映射的关闭仅用于工作进程独占的输入，调用者之后不再读取原映射；通用API和旧源码均未覆盖。树模型仅提前释放已不用的选择器及数组。\n')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',required=True,choices=['initialize','all','run','analyze','benchmark','report'])
    p.add_argument('--parent',type=Path,default=BASE/'postdefense_v1');p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--resume',action='store_true');a=p.parse_args(argv)
    if a.phase=='initialize':initialize(a.parent,a.root,a.resume);return
    frozen=read_freeze(a.root)
    if frozen.get('execution_variant',{}).get('name')!='owned_mapping_mem_v2':raise ValueError('wrong memory execution identity')
    original=core.monitored_process
    def dispatch(command,*args,**kwargs):
        command=list(command)
        job=None
        if len(command)>2 and command[1:3]==['-m','intraday_volatility.postdefense_train']:
            command[2]='intraday_volatility.memory_variant'
            job=json.loads(command[command.index('--job')+1])
        result=original(command,*args,**kwargs)
        if job is not None:failed_spec_equivalence_gate(a.root,job)
        return result
    # Explicit dispatch is part of this frozen execution variant, not an edit
    # to the original worker or its model/optimizer implementation.
    core.monitored_process=dispatch
    for phase in (('run','analyze','benchmark','report') if a.phase=='all' else [a.phase]):
        core.main(['--phase',phase,'--root',str(a.root),*(['--resume'] if a.resume else [])])
        if phase=='analyze':preserve_source_training_costs(a.root)


if __name__=='__main__':main()
