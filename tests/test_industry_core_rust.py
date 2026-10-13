"""Causality and canonical-key rejection through the production Rust CLI."""
import subprocess
from datetime import date,timedelta
from pathlib import Path
import numpy as np
import polars as pl
import pytest


@pytest.mark.parametrize("horizon,bins", [(30,8),(60,4)])
def test_rust_independent_industry_channels_and_future_mutation(tmp_path,horizon,bins):
    n=200;index=np.arange(n);days=[date(2024,1,1)+timedelta(days=int(i//bins)) for i in index]
    stock=pl.DataFrame({'trade_date':days,'slot':index%bins,'ts_code':['a']*n,'session':np.where(index%bins<bins//2,'AM','PM'),'time_block':(index%bins%(bins//2)).astype(np.int16),'is_member':[True]*n,'is_observed':[True]*n,'log_rv':index*.01,'return':index*.001,'rv_zero_before_clip':[False]*n})
    market=stock.select('trade_date','slot',(pl.col('log_rv')+2).alias('market_log_rv'))
    peer=market.with_columns(pl.col('market_log_rv')+3)
    for name,f in [('stock',stock),('market',market),('peer',peer)]:f.write_parquet(tmp_path/f'{name}.parquet')
    binary=Path('rust/target/release/intraday-vol-features-v3-rust').resolve()
    def run(channels,name,scheme='universal'):
        output=tmp_path/f'{name}.parquet'
        cmd=[str(binary),'--input',str(tmp_path/'stock.parquet'),'--market-input',str(tmp_path/'market.parquet'),'--industry-input',str(tmp_path/'peer.parquet'),'--output',str(output),'--horizon',str(horizon),'--model','ols','--scheme',scheme,'--zero-policy','origin-and-target']
        if channels:cmd+=['--channels',channels]
        subprocess.run(cmd,check=True,capture_output=True)
        return pl.read_parquet(output)
    d=run('own,market,industry','d');e=run('own,market,repeat_market','e')
    assert d.select(pl.col('^f_.*$')).row(0)[:3]==(0.,2.,5.)
    assert e.select(pl.col('^f_.*$')).row(0)[:3]==(0.,2.,2.)
    for channels,legacy_scheme in [('own','universal'),('own,market','augmented')]:
        assert run(channels,'custom').equals(run(None,'legacy',legacy_scheme))
    # Changing future values cannot change features at an earlier origin.
    peer.with_row_index('i').with_columns(pl.when(pl.col('i')>180).then(pl.lit(999.)).otherwise(pl.col('market_log_rv')).alias('market_log_rv')).drop('i').write_parquet(tmp_path/'peer.parquet')
    changed=run('own,market,industry','changed')
    np.testing.assert_array_equal(d.select(pl.col('^f_.*$')).to_numpy()[:22],changed.select(pl.col('^f_.*$')).to_numpy()[:22])
    peer.head(n-1).write_parquet(tmp_path/'peer.parquet')
    with pytest.raises(subprocess.CalledProcessError):run('own,market,industry','missing')
