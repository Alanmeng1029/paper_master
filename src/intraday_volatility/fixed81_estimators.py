"""Author neural architecture and training-only normalization primitives.

The sample eligibility policy belongs to the Rust sample contract, not here.
"""
import numpy as np
import mmap
import os
from pathlib import Path
import tempfile
import time
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, Sampler
from copy import deepcopy


def require_accelerator():
    """Require a GPU accelerator (CUDA or Mac MPS); CPU fallback is forbidden."""
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK','0')!='0':
        raise RuntimeError('CPU fallback is forbidden; unset PYTORCH_ENABLE_MPS_FALLBACK or set it to 0')
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    raise RuntimeError('GPU (CUDA/MPS) is unavailable in this process; CPU training is forbidden')


def require_mps():
    """Backward-compatible alias returning CUDA (when available) or Mac MPS."""
    return require_accelerator()


def sync_device(device):
    kind = device.type if isinstance(device, torch.device) else str(device).split(':')[0]
    if kind == 'cuda':
        torch.cuda.synchronize(device)
    elif kind == 'mps':
        torch.mps.synchronize()


def empty_device_cache(device):
    kind = device.type if isinstance(device, torch.device) else str(device).split(':')[0]
    if kind == 'cuda':
        torch.cuda.empty_cache()
    elif kind == 'mps':
        torch.mps.empty_cache()


def device_memory_stats(device):
    kind = device.type if isinstance(device, torch.device) else str(device).split(':')[0]
    if kind == 'mps':
        return {
            'mps_tensor_bytes': torch.mps.current_allocated_memory(),
            'mps_driver_bytes': torch.mps.driver_allocated_memory(),
        }
    if kind == 'cuda':
        return {
            'mps_tensor_bytes': 0,
            'mps_driver_bytes': 0,
            'cuda_allocated_bytes': torch.cuda.memory_allocated(device),
            'cuda_reserved_bytes': torch.cuda.memory_reserved(device),
        }
    return {'mps_tensor_bytes': 0, 'mps_driver_bytes': 0}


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


class PaperLSTM(nn.Module):
    """Appendix-B two-layer 128/64 LSTM with independent sample states."""
    def __init__(self, sequence_length: int, channels: int):
        super().__init__()
        if min(sequence_length, channels) < 1:
            raise ValueError("positive LSTM sequence dimensions required")
        self.sequence_length = sequence_length
        self.channels = channels
        self.lstm_1 = nn.LSTM(input_size=channels, hidden_size=128, batch_first=True)
        self.lstm_2 = nn.LSTM(input_size=128, hidden_size=64, batch_first=True)
        self.output = nn.Linear(64, 1)

    def forward(self, values):
        if values.ndim == 2:
            if values.shape[1] != self.sequence_length * self.channels:
                raise ValueError("flat LSTM input has the wrong width")
            values = values.reshape(-1, self.sequence_length, self.channels)
        if values.ndim != 3 or values.shape[1:] != (self.sequence_length, self.channels):
            raise ValueError("LSTM input must be batch x sequence x channels")
        sequence, _ = self.lstm_1(values)
        sequence, _ = self.lstm_2(sequence)
        return self.output(sequence[:, -1, :])


def paper_lstm(sequence_length: int, channels: int) -> nn.Module:
    return PaperLSTM(sequence_length, channels)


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
        # Fetch a whole sampled batch at once.  The custom collator below turns
        # these two contiguous arrays into tensors directly; returning a list
        # of row tuples would make default_collate rebuild 1,024 tiny tensors
        # every optimizer step.
        x=np.asarray(self.x_stats.transform(self.x[indices]),dtype=np.float32)
        y=np.asarray(self.y_stats.transform(self.y[indices]),dtype=np.float32)
        return x,y


class ArrayRows(Dataset):
    """Batch an already normalized float32 array without repeated transforms."""
    def __init__(self, x, y):
        if len(x)!=len(y): raise ValueError('X/y row mismatch')
        self.x,self.y=x,y

    def __len__(self): return len(self.y)

    def __getitem__(self,index): return self.x[index],self.y[index]

    def __getitems__(self,indices):
        return np.asarray(self.x[indices],dtype=np.float32),np.asarray(self.y[indices],dtype=np.float32)


class BufferedShuffleBatchSampler(Sampler):
    """Shuffle rows within bounded contiguous buffers to avoid mmap thrash."""
    def __init__(self, rows, batch_size, buffer_rows):
        if min(rows,batch_size,buffer_rows)<1: raise ValueError('positive sampler sizes required')
        if rows%batch_size==1: raise ValueError('BatchNorm singleton final batch')
        self.rows,self.batch_size=rows,batch_size
        self.buffer_rows=max(batch_size,(buffer_rows//batch_size)*batch_size)

    def __len__(self): return (self.rows+self.batch_size-1)//self.batch_size

    def __iter__(self):
        starts=list(range(0,self.rows,self.buffer_rows))
        for block in torch.randperm(len(starts)).tolist():
            start=starts[block]; stop=min(start+self.buffer_rows,self.rows)
            order=(torch.randperm(stop-start)+start).tolist()
            for offset in range(0,len(order),self.batch_size):
                yield order[offset:offset+self.batch_size]


def normalized_batch_collate(batch):
    """Convert the batched Dataset result without per-row tensor stacking."""
    if not isinstance(batch, tuple) or len(batch) != 2:
        raise ValueError("NormalizedRows must supply one (X, y) batch")
    x, y = batch
    return (torch.from_numpy(x) if isinstance(x, np.ndarray) else x,
            torch.from_numpy(y) if isinstance(y, np.ndarray) else y)


def fit_author_mlp(train_x,train_y,valid_x,valid_y,*,seed=42,epochs=200,batch_size=1024,patience=10,learning_rate=.001,progress=None,finite_check_interval=64,normalized_f32_cache=False,normalized_cache_memory_gib=0.,memmap_shuffle_buffer_gib=0.):
    """Fit only training rows; validate each epoch and restore best weights.

    Validation is evaluated in bounded batches with sample-weighted MSE, an
    execution adaptation of the author's single validation batch. No refit.
    Input split and sample policy are the caller's responsibility.
    """
    if min(len(train_y),len(valid_y),epochs,batch_size,finite_check_interval)<1: raise ValueError('empty fit or invalid limits')
    if min(normalized_cache_memory_gib,memmap_shuffle_buffer_gib)<0: raise ValueError('nonnegative cache limits required')
    if batch_size<2 or len(train_y)%batch_size==1:
        raise ValueError('BatchNorm singleton last batch; explicit batching adaptation required')
    device=require_mps()
    torch.manual_seed(seed)
    x_stats=AuthorNormalization(train_x)
    y_stats=AuthorNormalization(train_y)
    cache=None
    if normalized_f32_cache:
        normalized_bytes=(train_x.size+valid_x.size)*np.dtype('float32').itemsize
        cache_in_memory=normalized_cache_memory_gib>0 and normalized_bytes<=normalized_cache_memory_gib*2**30
        if cache_in_memory:
            cached_train_x=np.empty(train_x.shape,dtype=np.float32,order='C')
            cached_valid_x=np.empty(valid_x.shape,dtype=np.float32,order='C')
        else:
            cache=tempfile.TemporaryDirectory(prefix='fixed81-normalized-f32-')
            cache_root=Path(cache.name)
            cached_train_x=np.memmap(cache_root/'train.bin',dtype='float32',mode='w+',shape=train_x.shape,order='C')
            cached_valid_x=np.memmap(cache_root/'valid.bin',dtype='float32',mode='w+',shape=valid_x.shape,order='C')
        chunk_rows=max(batch_size,65536)
        for source,target in [(train_x,cached_train_x),(valid_x,cached_valid_x)]:
            for offset in range(0,len(source),chunk_rows):
                target[offset:offset+chunk_rows]=np.asarray(x_stats.transform(source[offset:offset+chunk_rows]),dtype=np.float32)
            if isinstance(target,np.memmap): target.flush()
            if isinstance(source,np.memmap): source._mmap.madvise(mmap.MADV_DONTNEED)
        cached_train_y=np.asarray(y_stats.transform(train_y),dtype=np.float32)
        cached_valid_y=np.asarray(y_stats.transform(valid_y),dtype=np.float32)
        train_data=ArrayRows(cached_train_x,cached_train_y)
        validation_data=ArrayRows(cached_valid_x,cached_valid_y)
    else:
        normalized_bytes=0; cache_in_memory=False
        train_data=NormalizedRows(train_x,train_y,x_stats,y_stats)
        validation_data=NormalizedRows(valid_x,valid_y,x_stats,y_stats)
    buffered_shuffle=normalized_f32_cache and not cache_in_memory and memmap_shuffle_buffer_gib>0
    if buffered_shuffle:
        buffer_rows=int(memmap_shuffle_buffer_gib*2**30/(train_x.shape[1]*np.dtype('float32').itemsize))
        batch_sampler=BufferedShuffleBatchSampler(len(train_data),batch_size,buffer_rows)
        train=DataLoader(train_data,batch_sampler=batch_sampler,collate_fn=normalized_batch_collate)
    else:
        buffer_rows=0
        train=DataLoader(train_data,batch_size=batch_size,shuffle=True,collate_fn=normalized_batch_collate)
    validation=DataLoader(validation_data,batch_size=batch_size,shuffle=False,
                          collate_fn=normalized_batch_collate)
    model=author_mlp(train_x.shape[1]).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=learning_rate,eps=1e-8)
    stopping=BestValidationWeights(patience)
    history=[]
    for epoch in range(epochs):
        epoch_started=time.perf_counter()
        model.train()
        for batch_index,(x,y) in enumerate(train):
            x=x.to(device); y=y.to(device)
            optimizer.zero_grad()
            loss=nn.functional.mse_loss(model(x).view(-1),y.view(-1))
            # Calling Tensor.__bool__ synchronizes MPS.  Sampling this check
            # keeps the same nonfinite guard without serializing every small
            # optimizer step behind a CPU round-trip.
            if batch_index % finite_check_interval == 0 and not torch.isfinite(loss).item():
                raise ValueError('nonfinite training loss')
            loss.backward(); optimizer.step()
        if not torch.isfinite(loss).item(): raise ValueError('nonfinite training loss')
        sync_device(device); training_seconds=time.perf_counter()-epoch_started
        validation_started=time.perf_counter()
        model.eval(); total=0.; n=0
        with torch.no_grad():
            for x,y in validation:
                x=x.to(device); y=y.to(device)
                total+=nn.functional.mse_loss(model(x).view(-1),y.view(-1),reduction='sum').item()
                n+=len(y)
        loss=total/n
        validation_seconds=time.perf_counter()-validation_started
        history.append({'epoch':epoch,'validation_mse_standardized':loss,
                        'training_seconds':training_seconds,'validation_seconds':validation_seconds,
                        'epoch_seconds':time.perf_counter()-epoch_started})
        if progress is not None: progress(history[-1])
        if stopping.update(loss,model,epoch): break
    stopping.restore(model); model.eval()
    sync_device(device)
    audit={'epochs':history,'best_epoch':stopping.best_epoch,
        'best_validation_loss':stopping.best_loss,'refit':False,
        'device':str(next(model.parameters()).device),'cpu_fallback':False,
        **device_memory_stats(device),
        'normalized_f32_cache':normalized_f32_cache,
        'normalized_cache_bytes':normalized_bytes,
        'normalized_cache_storage':'memory' if cache_in_memory else ('memmap' if normalized_f32_cache else 'none'),
        'normalized_cache_memory_gib_limit':normalized_cache_memory_gib,
        'shuffle_policy':'buffered_random' if buffered_shuffle else 'global_random',
        'shuffle_buffer_rows':buffer_rows,
        'shuffle_buffer_gib_limit':memmap_shuffle_buffer_gib,
        'finite_check_interval_batches':finite_check_interval,
        'early_stop_tie_policy':'strict improvement; unavailable author helper',
        'validation_execution':'bounded batches with sample-weighted MSE'}
    if cache is not None: cache.cleanup()
    return model,x_stats,y_stats,audit


def normalize_float32_blocks(values, stats, block_rows):
    """Bound temporary memory without changing any normalization arithmetic."""
    if block_rows < 1:
        raise ValueError("positive normalization block size required")
    if os.environ.get("POSTDEFENSE_LOW_MEM", "0") == "1":
        from .memory_variant import normalize_owned_memmap
        return normalize_owned_memmap(values, stats, block_rows)
    result = np.empty(values.shape, dtype=np.float32)
    for offset in range(0, len(values), block_rows):
        result[offset:offset + block_rows] = np.asarray(
            stats.transform(values[offset:offset + block_rows]), dtype=np.float32)
    if isinstance(values, np.memmap):
        values._mmap.madvise(mmap.MADV_DONTNEED)
    return result


def fit_paper_lstm(train_x, train_y, valid_x, valid_y, *, sequence_length, channels,
                   seed=42, epochs=100, batch_size=1024, patience=10,
                   learning_rate=.001, progress=None, finite_check_interval=16, normalization_block_rows=None,
                   model_factory=None):
    """Fit the paper-specified LSTM on MPS and restore its best validation weights."""
    if train_x.ndim != 2 or valid_x.ndim != 2:
        raise ValueError("LSTM fitting expects flat feature matrices")
    if train_x.shape[1] != sequence_length * channels or valid_x.shape[1] != train_x.shape[1]:
        raise ValueError("LSTM sequence shape does not match the feature width")
    if min(len(train_y), len(valid_y), epochs, batch_size, patience, finite_check_interval) < 1:
        raise ValueError("empty LSTM fit or invalid limits")
    device = require_mps()
    torch.manual_seed(seed)
    x_stats = AuthorNormalization(train_x)
    y_stats = AuthorNormalization(train_y)
    if normalization_block_rows is None:
        normalized_train_x = np.asarray(x_stats.transform(train_x), dtype=np.float32)
        normalized_valid_x = np.asarray(x_stats.transform(valid_x), dtype=np.float32)
    else:
        normalized_train_x = normalize_float32_blocks(train_x, x_stats, normalization_block_rows)
        normalized_valid_x = normalize_float32_blocks(valid_x, x_stats, normalization_block_rows)
    normalized_train_y = np.asarray(y_stats.transform(train_y), dtype=np.float32)
    normalized_valid_y = np.asarray(y_stats.transform(valid_y), dtype=np.float32)
    train = DataLoader(ArrayRows(normalized_train_x, normalized_train_y), batch_size=batch_size,
                       shuffle=True, collate_fn=normalized_batch_collate)
    validation = DataLoader(ArrayRows(normalized_valid_x, normalized_valid_y), batch_size=batch_size,
                            shuffle=False, collate_fn=normalized_batch_collate)
    model = (model_factory or paper_lstm)(sequence_length, channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, eps=1e-8)
    stopping = BestValidationWeights(patience)
    history = []
    for epoch in range(epochs):
        epoch_started = time.perf_counter()
        model.train()
        for batch_index, (x, y) in enumerate(train):
            x = x.to(device); y = y.to(device)
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(x).view(-1), y.view(-1))
            if batch_index % finite_check_interval == 0 and not torch.isfinite(loss).item():
                raise ValueError("nonfinite LSTM training loss")
            loss.backward(); optimizer.step()
        if not torch.isfinite(loss).item():
            raise ValueError("nonfinite LSTM training loss")
        sync_device(device); training_seconds = time.perf_counter() - epoch_started
        validation_started = time.perf_counter()
        model.eval(); total = 0.0; count = 0
        with torch.no_grad():
            for x, y in validation:
                x = x.to(device); y = y.to(device)
                total += nn.functional.mse_loss(model(x).view(-1), y.view(-1), reduction="sum").item()
                count += len(y)
        validation_loss = total / count
        row = {"epoch": epoch, "validation_mse_standardized": validation_loss,
               "training_seconds": training_seconds,
               "validation_seconds": time.perf_counter() - validation_started,
               "epoch_seconds": time.perf_counter() - epoch_started}
        history.append(row)
        if progress is not None:
            progress(row)
        if stopping.update(validation_loss, model, epoch):
            break
    stopping.restore(model); model.eval(); sync_device(device)
    audit = {"epochs": history, "best_epoch": stopping.best_epoch,
             "best_validation_loss": stopping.best_loss, "refit": False,
             "device": str(next(model.parameters()).device), "cpu_fallback": False,
             "architecture": {"hidden": [128, 64], "batch_norm": False,
                              "sequence_length": sequence_length, "channels": channels},
             "state_policy": "zero initial state for every independent batch",
             **device_memory_stats(device),
             "normalization": "training-only population moments by flattened sequence position",
             "normalization_block_rows": normalization_block_rows}
    return model, x_stats, y_stats, audit
