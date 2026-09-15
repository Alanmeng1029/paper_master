"""Compare primitives to actual author classes without executing author CLI."""
import ast
from pathlib import Path

import numpy as np
from sklearn.linear_model import Lasso
import torch
import pytest
from torch import nn

from intraday_volatility.fixed81_estimators import author_mlp, AuthorNormalization
from intraday_volatility.fixed81_estimators import BestValidationWeights, fit_author_mlp, require_mps, NormalizedRows, ArrayRows, BufferedShuffleBatchSampler, normalized_batch_collate, paper_lstm


def author_classes():
    path=Path('IntradayVoltility/hf_dnn.py')
    tree=ast.parse(path.read_text())
    definitions=[node for node in tree.body if isinstance(node,ast.ClassDef) and node.name in ('DNN','mean_var')]
    env={'np':np,'nn':nn}
    exec(compile(ast.Module(body=definitions,type_ignores=[]),str(path),'exec'),env)
    return env


def test_actual_author_mlp_weights_and_outputs():
    author=author_classes()['DNN']
    torch.manual_seed(42); reference=author(320,1).eval()
    torch.manual_seed(42); actual=author_mlp(320).eval()
    for left,right in zip(reference.parameters(),actual.parameters(),strict=True):
        torch.testing.assert_close(left,right,rtol=0,atol=0)
    x=torch.randn(37,320)
    torch.testing.assert_close(actual(x),reference(x),rtol=0,atol=0)
    assert actual[1].eps==actual[4].eps==0.8


def test_actual_author_normalization_and_inverse():
    rng=np.random.default_rng(42)
    training=rng.normal(size=(80,20,2)); test=rng.normal(size=(15,20,2))+3
    reference=author_classes()['mean_var'](training)
    actual=AuthorNormalization(training)
    np.testing.assert_array_equal(actual.transform(test),reference.preprocess(test))
    np.testing.assert_array_equal(actual.inverse(test),reference.back(test))


def test_native_lasso_memmap_equals_author_array_fit(tmp_path):
    rng=np.random.default_rng(42)
    x=rng.normal(size=(700,32)); x[:,1::2]*=.001
    y=x[:,0]*.4+x[:,2]*.2+rng.normal(size=700)*.1
    reference=Lasso(alpha=1e-4,tol=1e-3).fit(x,y)
    mapped=np.memmap(tmp_path/'train.bin',dtype='float64',mode='w+',shape=x.shape,order='F')
    mapped[:]=x; mapped.flush()
    actual=Lasso(alpha=1e-4,tol=1e-3,max_iter=1000,copy_X=False).fit(mapped,y)
    np.testing.assert_allclose(actual.predict(x),reference.predict(x),rtol=1e-12,atol=1e-12)
    assert actual.n_iter_==reference.n_iter_


def test_bounded_population_statistics_match_author_and_ignore_validation(tmp_path):
    rng=np.random.default_rng(4)
    values=rng.normal(size=(20001,20,2))
    mapped=np.memmap(tmp_path/'stats.bin',dtype='float64',mode='w+',shape=values.shape)
    mapped[:]=values
    reference=author_classes()['mean_var'](values)
    actual=AuthorNormalization(mapped)
    test=rng.normal(size=(7,20,2))+20
    np.testing.assert_allclose(actual.transform(test),reference.preprocess(test),rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(actual.inverse(test),reference.back(test),rtol=1e-12,atol=1e-12)


def test_best_checkpoint_is_copy_and_restores_best_not_last():
    model=nn.Linear(2,1)
    stopping=BestValidationWeights(patience=2)
    with torch.no_grad(): model.weight.fill_(1)
    assert not stopping.update(2.,model,0)
    with torch.no_grad(): model.weight.fill_(3)
    assert not stopping.update(1.,model,1)
    with torch.no_grad(): model.weight.fill_(9)
    assert not stopping.update(1.,model,2)
    assert stopping.update(1.5,model,3)
    stopping.restore(model)
    torch.testing.assert_close(model.weight,torch.full_like(model.weight,3))
    assert stopping.best_epoch==1


def test_paper_lstm_has_128_64_layers_and_accepts_flat_oldest_first_sequence():
    model = paper_lstm(sequence_length=5, channels=2)
    assert model.lstm_1.input_size == 2 and model.lstm_1.hidden_size == 128
    assert model.lstm_2.input_size == 128 and model.lstm_2.hidden_size == 64
    assert not any(isinstance(layer, torch.nn.BatchNorm1d) for layer in model.modules())
    values = torch.arange(30, dtype=torch.float32).reshape(3, 10)
    assert model(values).shape == (3, 1)
    with pytest.raises(ValueError, match="wrong width"):
        model(torch.zeros(3, 9))


@pytest.mark.skipif(not torch.backends.mps.is_available(),reason='real MPS GPU required; no CPU training fallback')
def test_mlp_fit_uses_training_statistics_and_restored_validation_loss():
    torch.set_num_threads(2)
    rng=np.random.default_rng(9)
    x=rng.normal(size=(96,6)); y=x[:,0]*.3+rng.normal(size=96)*.1
    vx=rng.normal(size=(24,6))+1; vy=vx[:,0]*.3
    model,x_stats,y_stats,audit=fit_author_mlp(x,y,vx,vy,epochs=3,batch_size=32,patience=2)
    np.testing.assert_array_equal(x_stats.mean,x.mean(axis=0))
    with torch.no_grad():
        pred=model(torch.tensor(x_stats.transform(vx),dtype=torch.float32,device='mps')).view(-1)
        loss=nn.functional.mse_loss(pred,torch.tensor(y_stats.transform(vy),dtype=torch.float32,device='mps')).item()
    np.testing.assert_allclose(loss,audit['best_validation_loss'],rtol=1e-6)
    assert audit['refit'] is False
    assert audit['device'].startswith('mps') and audit['cpu_fallback'] is False


def test_mlp_refuses_cpu_fallback_and_unavailable_gpu(monkeypatch):
    monkeypatch.setenv('PYTORCH_ENABLE_MPS_FALLBACK','1')
    with pytest.raises(RuntimeError,match='fallback is forbidden'): require_mps()
    monkeypatch.setenv('PYTORCH_ENABLE_MPS_FALLBACK','0')
    monkeypatch.setattr(torch.backends.mps,'is_available',lambda:False)
    with pytest.raises(RuntimeError,match='CPU training is forbidden'): require_mps()


def test_batched_normalization_keeps_exact_values_and_shuffle_order():
    from torch.utils.data import DataLoader, Dataset
    rng=np.random.default_rng(5); x=rng.normal(size=(105,7)); y=rng.normal(size=105)
    batched=NormalizedRows(x,y,AuthorNormalization(x),AuthorNormalization(y))
    class RowOnly(Dataset):
        def __len__(self): return len(batched)
        def __getitem__(self,i): return batched[i]
    torch.manual_seed(42)
    reference=list(DataLoader(RowOnly(),batch_size=32,shuffle=True))
    torch.manual_seed(42)
    actual=list(DataLoader(batched,batch_size=32,shuffle=True,collate_fn=normalized_batch_collate))
    for (x1,y1),(x2,y2) in zip(reference,actual,strict=True):
        torch.testing.assert_close(x1,x2,rtol=0,atol=0)
        torch.testing.assert_close(y1,y2,rtol=0,atol=0)


def test_pre_normalized_float32_batches_match_direct_normalization():
    from torch.utils.data import DataLoader
    rng=np.random.default_rng(8); x=rng.normal(size=(129,11)); y=rng.normal(size=129)
    xstats=AuthorNormalization(x); ystats=AuthorNormalization(y)
    direct=NormalizedRows(x,y,xstats,ystats)
    cached=ArrayRows(np.asarray(xstats.transform(x),dtype=np.float32),
                     np.asarray(ystats.transform(y),dtype=np.float32))
    torch.manual_seed(42)
    expected=list(DataLoader(direct,batch_size=32,shuffle=True,collate_fn=normalized_batch_collate))
    torch.manual_seed(42)
    actual=list(DataLoader(cached,batch_size=32,shuffle=True,collate_fn=normalized_batch_collate))
    for (x1,y1),(x2,y2) in zip(expected,actual,strict=True):
        torch.testing.assert_close(x1,x2,rtol=0,atol=0)
        torch.testing.assert_close(y1,y2,rtol=0,atol=0)


def test_buffered_shuffle_covers_each_row_once_without_singletons():
    torch.manual_seed(42)
    sampler=BufferedShuffleBatchSampler(rows=1030,batch_size=32,buffer_rows=257)
    first=list(sampler); second=list(sampler)
    assert len(first)==len(sampler)==33
    assert sorted(i for batch in first for i in batch)==list(range(1030))
    assert all(2<=len(batch)<=32 for batch in first)
    assert first!=second
    assert all(max(batch)-min(batch)<256 for batch in first[:-1])
