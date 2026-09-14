"""Render separately estimated stock-level slot commonality with dispersion bars."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path('artifacts/research_v3_author/reports_current/slot_commonality_corrected')
rows=list(csv.DictReader((root/'slot_summary.csv').open()))
fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True,layout='constrained')
for ax,h in zip(axes,[10,30,60]):
    for sample,label in [('complete_observation','Complete observations'),('origin_nonzero','Origin nonzero')]:
        rr=sorted([r for r in rows if int(r['horizon_minutes'])==h and r['sample']==sample],key=lambda r:int(r['slot']))
        rr=[r for r in rr if r['mean_adjusted_r_squared']]
        if not rr:continue
        ax.errorbar([int(r['slot'])+1 for r in rr],[float(r['mean_adjusted_r_squared']) for r in rr],
            yerr=[float(r['std_across_stocks']) if r['std_across_stocks'] else 0 for r in rr],
            marker='o',ms=3,capsize=2,label=label)
    ax.set(title=f'{h}-minute',xlabel='Within-day slot');ax.grid(alpha=.2)
axes[0].set_ylabel('Stock-equal adjusted R²');axes[-1].legend(fontsize=8)
fig.suptitle('Intraday commonality | bars: cross-stock standard deviation')
for ext in ['png','svg']:fig.savefig(root/f'figure_5_corrected.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)
