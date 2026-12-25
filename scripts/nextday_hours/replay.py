"""Recheck the archived runs from original bytes. Only paths are relocated in replay manifests."""
from prepare import *
import os
os.chdir(here)
os.environ.update(PYTHONPATH=str(here/'src'),POLARS_MAX_THREADS='4',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
for k,d in olds.items():
 old=here/d
 src=read(old/'manifest.json')
 assert src['seed']==42 and src['execution_batch_size']==4096 and src['rows']==87388
 out=here/'checks'/k
 out.mkdir(exist_ok=True,parents=True)
 for f in old.iterdir():
  if f.name.startswith('window=') or f.name=='predictions.parquet':
   q=out/f.name
   if not q.exists():q.symlink_to(f,target_is_directory=f.is_dir())
 inputs={}
 for p,h in src['inputs'].items():
  rel=P(p).relative_to(root)
  file=here/rel
  if sha(file.read_bytes())!=h:
   assert k=='full' and rel.name in ['fixed81_nextday.py','train_fixed81_nextday_lstm.py']
   file=here/'original_full'/rel
   put(file,subprocess.check_output(['git','show','3f50dc4:'+str(rel)],cwd=root))
  assert sha(file.read_bytes())==h,file
  inputs[str(file)]=h
 m={**src,'inputs':inputs,'identity':{**src['identity'],'hashes':inputs}}
 put(out/'manifest.json',json.dumps(m,indent=2).encode())
 subprocess.run([sys.executable,'-B','scripts/validate_fixed81_nextday_lstm.py',str(out)],check=True)
 a,b=read(old/'validation.json'),read(out/'validation.json')
 for key in ['stock_equal_qlike','stock_equal_log_mse']:assert abs(a[key]-b[key])<1e-12
 print('restored and verified',k,flush=True)
