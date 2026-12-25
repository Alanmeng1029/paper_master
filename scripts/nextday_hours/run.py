from prepare import *
import os,time,datetime,concurrent.futures
os.chdir(here)
os.environ.update(PYTHONPATH=str(here/'src'),PYTORCH_ENABLE_MPS_FALLBACK='0',OMP_NUM_THREADS='4',POLARS_MAX_THREADS='4',OPENBLAS_NUM_THREADS='1')
py=[sys.executable,'-B','-u']
names=['full','open','am2','pm','close']
jobs=[(42,'am2')]+[(s,k) for s in (43,44) for k in names]
def log(*a):print(datetime.datetime.now().isoformat(timespec='seconds'),*a,flush=True)
def validate(s,k,out,cfg):
 with open(here/f'logs/{s}_{k}.validate','a') as v:
  code=subprocess.call(py+['scripts/validate_fixed81_nextday_lstm.py',str(out),'--config',cfg],stdout=v,stderr=v)
 if code:log('FAIL VALIDATE',s,k);return False
 v=read(out/'validation.json')
 log('passed',s,k,v['rows'],v['stock_equal_qlike'])
 return True
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
  tasks=[]
  for s,k in jobs:
   cfg='configs/author_v3_mlp_mps.yaml' if s==42 else f'configs/seed{s}.yaml'
   train='scripts/train_fixed81_nextday_lstm.py' if s==42 else f'scripts/train_seed{s}.py'
   out=here/'runs'/str(s)/k
   cmd=py+[train,'--config',cfg,'--task','intraday60m2daily','--scheme','augmented','--execution-batch-size','4096','--output-root',str(out)]
   if k!='full':cmd+=['--drop-sequence-positions',str(18+names.index(k))]
   if (out/'run.json').exists():cmd+=['--resume']
   log('start',s,k);t=time.monotonic()
   with (here/f'logs/{s}_{k}.log').open('a') as fp:
    print(json.dumps(cmd),file=fp,flush=True)
    rc=subprocess.call(cmd,stdout=fp,stderr=fp)
   if rc:log('FAIL TRAIN',s,k);sys.exit(rc)
   log('trained',s,k,round(time.monotonic()-t,1))
   tasks.append(pool.submit(validate,s,k,out,cfg))
  assert all(a.result() for a in tasks)
 log('DONE')
