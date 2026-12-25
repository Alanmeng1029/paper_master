"""Real fitting-input and tiny MPS training equivalence; no OOS experiment."""
from pathlib import Path
import gc
import hashlib
import json
import tempfile

import numpy as np
import torch

from intraday_volatility import fixed81_estimators as est
from intraday_volatility.memory_variant import normalize_owned_memmap
from intraday_volatility.postdefense import BASE,context,stock_features,digest
from intraday_volatility.fixed81_neural_data import split_for_neural
from intraday_volatility.postdefense_models import sequence_model
from intraday_volatility.postdefense_train import predict
from intraday_volatility.full_study import training_locks


def main():
    root=BASE/'postdefense_v1';out=root/'core_study_v1/proposals'
    original=est.normalize_float32_blocks;torch.set_num_threads(4);records=[]
    with training_locks(),tempfile.TemporaryDirectory() as tmp:
        for h,kind,scheme in [(30,'lstm','K'),(30,'attention','K'),(60,'lstm','B'),(60,'attention','K')]:
            job=dict(pool=81,horizon=h,model=kind,scheme=scheme,window=0,stages=['P2'] if kind=='lstm' else ['P5'])
            frozen,codes,keys,channels,zero=context(root,job)
            calendar=[__import__('datetime').date.fromisoformat(d) for d in frozen['calendar']]
            parts=[]
            for i in range(2):
                frame=stock_features(job,codes[i],i,keys,channels,zero)
                split,_=split_for_neural(frame,calendar,*frozen['windows'][0],240//h,250);parts.append(split)
            columns=[c for c in parts[0]['train'].columns if c.startswith('f_')]
            large=np.concatenate([p['train'].select(columns).to_numpy() for p in parts])
            mapped=np.memmap(Path(tmp)/'real.bin',mode='w+',dtype='float64',shape=large.shape);mapped[:]=large;mapped.flush()
            stats=est.AuthorNormalization(mapped)
            expected=original(mapped,stats,8192);mapped._mmap.close()
            mapped=np.memmap(Path(tmp)/'real.bin',mode='r+',dtype='float64',shape=large.shape)
            actual=normalize_owned_memmap(mapped,stats,8192)
            np.testing.assert_array_equal(actual,expected)
            digest_normalized=hashlib.sha256(memoryview(actual)).hexdigest()
            x=large[:512].copy();y=parts[0]['train']['target_log_rv'].to_numpy()[:512].copy()
            vx=parts[0]['validation'].select(columns).to_numpy()[:128].copy();vy=parts[0]['validation']['target_log_rv'].to_numpy()[:128].copy()
            del large,expected,actual,stats,mapped;gc.collect()
            seq=20 if h==30 else 80;states=[];forecasts=[];histories=[]
            for name,function in [('original',original),('remap',normalize_owned_memmap)]:
                train=np.memmap(Path(tmp)/f'{name}_train.bin',mode='w+',dtype='float64',shape=x.shape);train[:]=x;train.flush()
                valid=np.memmap(Path(tmp)/f'{name}_valid.bin',mode='w+',dtype='float64',shape=vx.shape);valid[:]=vx;valid.flush()
                est.normalize_float32_blocks=function
                model,xstats,ystats,audit=est.fit_paper_lstm(train,y,valid,vy,sequence_length=seq,channels=len(columns)//seq,
                    seed=42,epochs=2,batch_size=32,patience=2,learning_rate=.001,normalization_block_rows=63,
                    model_factory=lambda s,c:sequence_model(s,c,kind))
                states.append({k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
                stats=dict(x_mean=xstats.mean,x_variance=xstats.variance,y_mean=ystats.mean,y_variance=ystats.variance)
                forecasts.append(predict(model,stats,vx,kind));histories.append([e['validation_mse_standardized'] for e in audit['epochs']])
                for value in (train,valid):
                    if not value._mmap.closed:value._mmap.close()
                del model,train,valid,xstats,ystats;gc.collect();torch.mps.synchronize();torch.mps.empty_cache()
            for key in states[0]:torch.testing.assert_close(states[0][key],states[1][key],rtol=1e-6,atol=1e-6)
            np.testing.assert_allclose(forecasts[0],forecasts[1],rtol=1e-6,atol=1e-6)
            np.testing.assert_allclose(histories[0],histories[1],rtol=1e-6,atol=1e-6)
            record=dict(horizon=h,model=kind,scheme=scheme,real_normalization_sha256=digest_normalized,
                        exact_real_input_normalization=True,training_rows=512,validation_rows=128,epochs=2,seed=42,
                        max_parameter_error=max(float((states[0][k]-states[1][k]).abs().max()) for k in states[0]),
                        max_prediction_error=float(np.max(np.abs(forecasts[0]-forecasts[1]))))
            records.append(record);print(json.dumps(record),flush=True)
    est.normalize_float32_blocks=original
    atomic=dict(status='passed',purpose='equivalence validation, not added OOS experiments',cases=records,
                source_hash=digest(Path('src/intraday_volatility/memory_variant.py').resolve()),
                validation_script_hash=digest(Path(__file__).resolve()),parent_freeze_hash=digest(root/'freeze.json'))
    (out/'memory_variant_validation.json').write_text(json.dumps(atomic,indent=2))


if __name__=='__main__':main()
