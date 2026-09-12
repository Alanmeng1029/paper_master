"""Author neural architecture and training-only normalization primitives.

The sample eligibility policy belongs to the Rust sample contract, not here.
"""
import numpy as np
import os
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from copy import deepcopy


def require_mps():
    """The user requires Mac GPU training; CPU fallback is never acceptable."""
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK','0')!='0':
        raise RuntimeError('CPU fallback is forbidden; unset PYTORCH_ENABLE_MPS_FALLBACK or set it to 0')
    if not torch.backends.mps.is_available():
        raise RuntimeError('Mac MPS GPU is unavailable in this process; CPU training is forbidden')
    return torch.device('mps')


def author_mlp(input_size: int) -> nn.Module:
    if input_size < 1:
        raise ValueError('positive input width required')
    return nn.Sequential(
        nn.Linear(input_size, 128),
        nn.BatchNorm1d(128, eps=0.8),
        nn.LeakyReLU(0.2, inplace=True),
        nn.Linear(128, 32),
        nn.BatchNorm1d(32, eps=0.8),
        nn.LeakyReLU(0.2, inplace=True),
        nn.Linear(32, 1),
    )


class AuthorNormalization:
    """Population variance along training rows, as hf_dnn.mean_var.

    Constant features are an explicit error: do not silently insert a scaling
    epsilon absent from the author implementation.
    """
    def __init__(self, training: np.ndarray, block_rows=8192):
        if len(training)==0 or block_rows<1: raise ValueError('empty training statistics or invalid block size')
        if len(training)<=block_rows:
            self.mean = np.mean(training, axis=0)
            self.variance = np.var(training, axis=0)
        else:
            # Same population moments as the author, in two bounded passes.
            # Avoid np.var allocating another entire expanded training matrix.
            total=np.zeros(training.shape[1:],dtype=np.float64)
            for start in range(0,len(training),block_rows):
                total+=np.sum(training[start:start+block_rows],axis=0,dtype=np.float64)
            self.mean=total/len(training)
            total.fill(0.)
            for start in range(0,len(training),block_rows):
                delta=training[start:start+block_rows]-self.mean
                np.square(delta,out=delta)
                total+=np.sum(delta,axis=0,dtype=np.float64)
            self.variance=total/len(training)
        if not np.isfinite(self.mean).all() or not np.isfinite(self.variance).all() or (self.variance <= 0).any():
            raise ValueError('nonfinite or zero training variance')

    def transform(self, values):
        return (values-self.mean)/np.sqrt(self.variance)

    def inverse(self, values):
        return values*np.sqrt(self.variance)+self.mean


class BestValidationWeights:
    """Patience-based best-weight restoration; author helper is not distributed.

    Equal loss does not count as improvement. This explicit tie policy is an
    implementation adaptation and must be recorded, not claimed byte-identical
    to the unavailable pytorchtools.EarlyStopping dependency.
    """
    def __init__(self, patience=10):
        if patience < 1: raise ValueError('positive patience required')
        self.patience=patience
        self.best_loss=float('inf')
        self.best_epoch=None
        self.weights=None
        self.nonimproving=0

    def update(self, loss, model, epoch):
        if not np.isfinite(loss): raise ValueError('nonfinite validation loss')
        if loss < self.best_loss:
            self.best_loss=float(loss)
            self.best_epoch=epoch
            self.weights=deepcopy(model.state_dict())
            self.nonimproving=0
        else:
            self.nonimproving+=1
        return self.nonimproving >= self.patience

    def restore(self, model):
        if self.weights is None: raise ValueError('no validated weights')
        model.load_state_dict(self.weights)


class NormalizedRows(Dataset):
    """Normalize float64 Rust batches per row without copying a whole memmap."""
    def __init__(self, x, y, x_stats, y_stats):
        if len(x)!=len(y): raise ValueError('X/y row mismatch')
        self.x,self.y,self.x_stats,self.y_stats=x,y,x_stats,y_stats

    def __len__(self): return len(self.y)

    def __getitem__(self, index):
        return (np.asarray(self.x_stats.transform(self.x[index]),dtype=np.float32),
                np.asarray(self.y_stats.transform(self.y[index]),dtype=np.float32))

    def __getitems__(self, indices):
        # PyTorch's documented batched Dataset fetch keeps the same sampler
        # indices and default collate, but normalizes once per batch, not row.
        x=np.asarray(self.x_stats.transform(self.x[indices]),dtype=np.float32)
        y=np.asarray(self.y_stats.transform(self.y[indices]),dtype=np.float32)
        return list(zip(x,y))


def fit_author_mlp(train_x,train_y,valid_x,valid_y,*,seed=42,epochs=200,batch_size=1024,patience=10,learning_rate=.001,progress=None):
    """Fit only training rows; validate each epoch and restore best weights.

    Validation is evaluated in bounded batches with sample-weighted MSE, an
    execution adaptation of the author's single validation batch. No refit.
    Input split and sample policy are the caller's responsibility.
    """
    if min(len(train_y),len(valid_y),epochs,batch_size)<1: raise ValueError('empty fit or invalid limits')
    if batch_size<2 or len(train_y)%batch_size==1:
        raise ValueError('BatchNorm singleton last batch; explicit batching adaptation required')
    device=require_mps()
    torch.manual_seed(seed)
    x_stats=AuthorNormalization(train_x)
    y_stats=AuthorNormalization(train_y)
    train=DataLoader(NormalizedRows(train_x,train_y,x_stats,y_stats),batch_size=batch_size,shuffle=True)
    validation=DataLoader(NormalizedRows(valid_x,valid_y,x_stats,y_stats),batch_size=batch_size,shuffle=False)
    model=author_mlp(train_x.shape[1]).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=learning_rate,eps=1e-8)
    stopping=BestValidationWeights(patience)
    history=[]
    for epoch in range(epochs):
        model.train()
        for x,y in train:
            x=x.to(device); y=y.to(device)
            optimizer.zero_grad()
            loss=nn.functional.mse_loss(model(x).view(-1),y.view(-1))
            if not torch.isfinite(loss): raise ValueError('nonfinite training loss')
            loss.backward(); optimizer.step()
        model.eval(); total=0.; n=0
        with torch.no_grad():
            for x,y in validation:
                x=x.to(device); y=y.to(device)
                total+=nn.functional.mse_loss(model(x).view(-1),y.view(-1),reduction='sum').item()
                n+=len(y)
        loss=total/n
        history.append({'epoch':epoch,'validation_mse_standardized':loss})
        if progress is not None: progress(history[-1])
        if stopping.update(loss,model,epoch): break
    stopping.restore(model); model.eval()
    torch.mps.synchronize()
    return model,x_stats,y_stats,{'epochs':history,'best_epoch':stopping.best_epoch,
        'best_validation_loss':stopping.best_loss,'refit':False,
        'device':str(next(model.parameters()).device),'cpu_fallback':False,
        'mps_tensor_bytes':torch.mps.current_allocated_memory(),'mps_driver_bytes':torch.mps.driver_allocated_memory(),
        'early_stop_tie_policy':'strict improvement; unavailable author helper',
        'validation_execution':'bounded batches with sample-weighted MSE'}
