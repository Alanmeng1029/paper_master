"""Neural split/memmap contract: filter eligibility BEFORE fitting statistics."""
from pathlib import Path
import numpy as np
import polars as pl


def split_for_neural(frame, calendar, start, end, finish, bins, validation_days=250):
    validation_start=end-validation_days
    if not start<validation_start<end<finish<=len(calendar):
        raise ValueError('invalid neural time window')
    if frame['sample_eligible'].dtype!=pl.Boolean or frame['sample_eligible'].null_count():
        raise ValueError('missing or invalid eligibility mask')
    parts={}; audits=[]
    for split,left,right in [('train',start,validation_start),('validation',validation_start,end),('test',end,finish)]:
        grid=frame.filter(pl.col('trade_date')>=calendar[left])
        if right<len(calendar): grid=grid.filter(pl.col('trade_date')<calendar[right])
        expected=(right-left)*bins-int(right==len(calendar))
        if grid.height!=expected: raise ValueError(f'incomplete {split} grid')
        selected=grid.filter(pl.col('sample_eligible'))
        if not selected.height: raise ValueError(f'empty eligible {split}')
        parts[split]=selected
        audits.append({'split':split,'ts_code':grid['ts_code'][0],'grid_rows':grid.height,
                       'retained':selected.height,'excluded':grid.height-selected.height})
    return parts,audits


def pack_training_slices(paths, columns, output: Path):
    """Pack variable-length, already-filtered stock slices in stock order."""
    counts=[pl.scan_parquet(path).select(pl.len()).collect().item() for path in paths]
    if not counts or min(counts)<1: raise ValueError('empty training slice')
    x=np.memmap(output,dtype='float64',mode='w+',shape=(sum(counts),len(columns)),order='C')
    y=np.empty(sum(counts),dtype=np.float64)
    offset=0
    for path,count in zip(paths,counts,strict=True):
        frame=pl.read_parquet(path)
        values=frame.select(columns).to_numpy(); targets=frame['target_log_rv'].to_numpy()
        if not np.isfinite(values).all() or not np.isfinite(targets).all(): raise ValueError('nonfinite training data')
        x[offset:offset+count]=values; y[offset:offset+count]=targets; offset+=count
    x.flush()
    return x,y
