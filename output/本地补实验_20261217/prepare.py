"""Restore only frozen inputs needed by this study and verify against archive manifests."""
import json,hashlib,tarfile,subprocess,shutil
from pathlib import Path
from intraday_volatility import postdefense as pd
from intraday_volatility.io import atomic_json
OUT=Path(__file__).resolve().parent
SOURCE=pd.BASE
WORK=SOURCE/'local_supplement_20261217'
BASE=WORK/'data'
OLD=SOURCE/'postdefense_colab_v2'
V2=WORK/'v2'
def read(p):return json.loads(p.read_text())
def write_verified(data,rel,sha):
    dest=BASE/rel
    if BASE not in dest.resolve().parents or hashlib.sha256(data).hexdigest()!=sha:raise ValueError(rel)
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():dest.write_bytes(data)
    if pd.digest(dest)!=sha:raise ValueError(dest)
def restore(group,accept):
    archive=SOURCE.parent/'_archives_20261027'
    meta=read(archive/f'research_v3_author__{group}.manifest.json')
    wanted={r['path']:r['sha256'] for r in meta['files'] if accept(r['path'])}
    assert wanted
    missing={k:v for k,v in wanted.items() if not (BASE/Path(k).relative_to('research_v3_author')).exists()}
    if missing:
        with subprocess.Popen(['zstd','-dc',str(archive/meta['archive']['archive'])],stdout=subprocess.PIPE) as proc:
            with tarfile.open(mode='r|',fileobj=proc.stdout,bufsize=2**20) as stream:
                for m in stream:
                    if m.name in missing:
                        write_verified(stream.extractfile(m).read(),Path(m.name).relative_to('research_v3_author'),missing.pop(m.name))
            while proc.stdout.read(2**20):pass
            assert proc.wait()==0 and not missing
    pd.verify_hashes({str(BASE/Path(k).relative_to('research_v3_author')):v for k,v in wanted.items()})
    print(group,len(wanted),flush=True)
def prepare():
    z=SOURCE.parent/'colab_bundle'
    mf=read(z/'colab_inputs_minimal.manifest.json')
    assert pd.digest(z/mf['bundle'])==mf['bundle_sha256']
    files={f['path']:f['sha256'] for f in mf['files']}
    with tarfile.open(z/mf['bundle']) as t:
        for m in t:
            if m.isfile():write_verified(t.extractfile(m).read(),m.name,files.pop(m.name))
    assert not files
    for name in ('freeze.json','reports/validation.json','input_validation.json'):
        (V2/name).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(OLD/name,V2/name)
    print('bundle ready',flush=True)
    codes={s['ts_code'] for s in read(SOURCE/'postdefense_v1/unseen/window=2/audit.json')['stocks']}
    assert len(codes)==16
    for kind in ('mlp','lstm'):
        group='experiments_fixed81_zero_filtered_mps' if kind=='mlp' else 'experiments_fixed81'
        needed=set()
        for scheme in ['universal','augmented']:
            path=Path(group)/(f'horizon=30/model=mlp/scheme={scheme}' if kind=='mlp' else f'model=lstm/scheme={scheme}/horizon=30/layout=day')
            for w in (2,3,4):
                rel=path/f'window={w}/models.json'
                write_verified((SOURCE/rel).read_bytes(),rel,pd.digest(SOURCE/rel))
                entry=read(BASE/rel)['models'][0]
                assert sorted(entry['stocks'])==sorted(read(OLD/'freeze.json')['members']['81'])
                needed.update(str(Path('research_v3_author')/rel.parent/f) for f in entry['checkpoint_hashes'])
        restore(group,lambda f:f in needed)
        assert len(needed)==12 and all((BASE/Path(k).relative_to('research_v3_author')).is_file() for k in needed)
    for scheme in ['universal','augmented']:
        rel=f'experiments_fixed81_zero_filtered/horizon=30/model=ols/scheme={scheme}/models.json'
        write_verified((SOURCE/rel).read_bytes(),rel,pd.digest(SOURCE/rel))
    restore('postdefense_v1',lambda f:'/unseen/window=2/' in f)
    restore('intervals_by_stock',lambda f:f.split('/')[2].split('=')[-1] in codes and f.endswith('.parquet'))
    hashes={str(f):pd.digest(f) for f in BASE.rglob('*') if f.is_file()}
    atomic_json(dict(verified_inputs=len(hashes),hashes=hashes),WORK/'inventory.json')
if __name__=='__main__':prepare()
