"""Contracts for the frozen, pooled-69 industry extension (not industry pooling)."""
from pathlib import Path
import hashlib
import numpy as np
import polars as pl

CHANNELS = {'A': ['own'], 'B': ['own','market'], 'C': ['own','industry'],
            'D': ['own','market','industry'], 'E': ['own','market','repeat_market']}
VERSION = 'industry_core_frozen_v1'

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def nextday_channels(frame, industry_rows, scheme):
    keys=['trade_date','target_trade_date','ts_code']
    invariant=keys+['target_daily_log_rv','sample_eligible']
    if not frame.select(invariant).equals(industry_rows.select(invariant)):
        raise ValueError('industry rows changed next-day keys, labels or eligibility')
    own=sorted(c for c in frame.columns if c.startswith('own_'))
    market=sorted(c for c in frame.columns if c.startswith('market_'))
    peer=sorted(c for c in industry_rows.columns if c.startswith('market_'))
    if not own or len(own)!=len(market) or len(own)!=len(peer):
        raise ValueError('incomplete next-day channels')
    sources={'own':frame.select(own).to_numpy(),'market':frame.select(market).to_numpy(),
             'repeat_market':frame.select(market).to_numpy(),'industry':industry_rows.select(peer).to_numpy()}
    names=CHANNELS[scheme]
    values=np.stack([sources[name] for name in names],axis=2).reshape(frame.height,-1)
    if not np.isfinite(values).all(): raise ValueError('nonfinite next-day features')
    columns=[f'f_{i:04}' for i in range(values.shape[1])]
    return (frame.select(invariant).rename({'target_daily_log_rv':'target_log_rv'})
            .hstack(pl.DataFrame(values,schema=columns))),len(own),len(names)

def assert_predictions(frames):
    reference=None
    for frame in frames:
        keys=[c for c in ['ts_code','trade_date','target_trade_date','session','time_block','window'] if c in frame.columns]
        frame=frame.sort(keys)
        if frame.unique(keys).height!=frame.height: raise ValueError('duplicate prediction keys')
        if not np.isfinite(frame.select('target_log_rv','prediction_log_rv').to_numpy()).all():
            raise ValueError('nonfinite predictions or labels')
        invariant=frame.select(keys+['target_log_rv'])
        if reference is not None and not invariant.equals(reference):
            raise ValueError('prediction keys/labels/windows differ')
        reference=invariant
