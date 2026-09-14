"""Render separately estimated stock-level slot commonality without optional dependencies."""
from pathlib import Path
import csv
from generate_fixed81_commonality import svg_line_chart

root=Path('artifacts/research_v3_author/reports_current/slot_commonality_corrected')
rows=list(csv.DictReader((root/'slot_summary.csv').open()))
series={}
for h in [10,30,60]:
    for sample,label in [('complete_observation','Complete observations'),('origin_nonzero','Origin nonzero')]:
        rr=sorted([r for r in rows if int(r['horizon_minutes'])==h and r['sample']==sample],key=lambda r:int(r['slot']))
        rr=[r for r in rr if r['mean_adjusted_r_squared']]
        if rr:
            series[f'{h}m {label}']=[(int(r['slot'])+1,float(r['mean_adjusted_r_squared'])) for r in rr]
svg_line_chart(root/'figure_5_corrected.svg', 'Intraday RV commonality by slot', series,
               'within-day slot', 'stock-equal adjusted R²')
print({'output':str(root/'figure_5_corrected.svg'),'series':len(series),
       'note':'cross-stock standard deviations are retained in slot_summary.csv'})
