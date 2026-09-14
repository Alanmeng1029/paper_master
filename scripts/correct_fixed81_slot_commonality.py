"""Re-estimate paper Figure 5 in RV levels per Eq. (5)-(6).

Writes a separate correction artifact; preserves the original pooled-regression plot.
Run after the training queue to avoid competing for production resources.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import polars as pl
from generate_fixed81_commonality import adjusted_r_squared, observation_frame, write_csv


def add_paper_rv(frame):
    """Recover clipped RV levels and form the Eq. (6) arithmetic market RV."""
    return frame.with_columns(pl.col('log_rv').exp().alias('rv')).with_columns(
        pl.col('rv').mean().over(['trade_date', 'slot']).alias('market_rv'))


def estimate(frame, horizon, nonzero=False):
    use = add_paper_rv(frame)
    use = use.filter(~pl.col('rv_zero_before_clip')) if nonzero else use
    result=[]
    for (slot,code), group in use.group_by(['slot','ts_code']):
        value, state = adjusted_r_squared(group['rv'].to_numpy(),group['market_rv'].to_numpy())
        result.append(dict(horizon_minutes=horizon,sample='origin_nonzero' if nonzero else 'complete_observation',
                           slot=int(slot),ts_code=code,n=group.height,adjusted_r_squared=value,status=state))
    return sorted(result,key=lambda r:(r['slot'],r['ts_code']))


def summarize(rows):
    groups={}
    for row in rows:
        groups.setdefault((row['horizon_minutes'],row['sample'],row['slot']),[]).append(row)
    result=[]
    for (h,s,slot), rr in sorted(groups.items()):
        valid=[r['adjusted_r_squared'] for r in rr if r['status']=='estimated']
        result.append(dict(horizon_minutes=h,sample=s,slot=slot,stocks=len(rr),estimated_stocks=len(valid),
                           mean_adjusted_r_squared=float(np.mean(valid)) if valid else None,
                           std_across_stocks=float(np.std(valid,ddof=1)) if len(valid)>1 else None))
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('artifacts/research_v3_author'))
    parser.add_argument('--output',type=Path,default=Path('artifacts/research_v3_author/reports_current/slot_commonality_corrected'))
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    records=[]; hashes={}
    for h in [10,30,60]:
        frame=observation_frame(args.root,h)
        for nonzero in [False,True]:records.extend(estimate(frame,h,nonzero))
        for p in sorted((args.root/'observations_fixed81_zero_flags'/f'horizon={h}').rglob('*.parquet')):
            hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    summaries=summarize(records)
    write_csv(args.output/'stock_slot_regressions.csv',records)
    write_csv(args.output/'slot_summary.csv',summaries)
    (args.output/'manifest.json').write_text(json.dumps(dict(inputs=hashes,
        script_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        estimation='Eq. (5)-(6): per stock RV-level regression on arithmetic-mean market RV, by slot across dates; equal-stock mean and sample std; retain negative adjusted R2',
        note='std is cross-stock dispersion, not standard error; missing/constant regressions are retained in detail'),indent=2))
    (args.output/'REPORT.md').write_text('# Corrected intraday commonality\n\n'
        'Following Eq. (5)-(6), each stock and slot is regressed in RV levels on the contemporaneous arithmetic-mean market RV across dates. '
        'The available clipped RV level is recovered by exponentiating stored log RV. Aggregate estimated adjusted R² values with equal stock weights. '
        'The standard deviation measures cross-stock dispersion, not a confidence interval. '
        'Complete-observation and origin-nonzero samples are kept separate. '
        'Read estimated_stocks to identify degenerate regressions. The existing pooled-regression figure is superseded for this purpose.\n')
    print(json.dumps({'output':str(args.output),'regressions':len(records),'summary_rows':len(summaries)}))


if __name__=='__main__': main()
