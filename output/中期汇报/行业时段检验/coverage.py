import csv
from statistics import mean
from pathlib import Path
root=Path(__file__).resolve().parent
keys={}
by={}
for r in csv.DictReader((root/'stocks.csv').open()):
    if r['metric']=='qlike':
        keys[int(r['h']),r['ts_code'],r['model']]=float(r['loss'])
        by[r['ts_code']]=r['industry']
rows=[]
for g in sorted(set(by.values())):
    codes=[c for c in by if by[c]==g]
    row=dict(industry=g,n=len(codes))
    for mode in ['slot','add','cell']:
        for h in (30,60):
            wins=[keys[h,c,'B_'+mode]-keys[h,c,'I_'+mode] for c in codes]
            row[mode+str(h)]=mean(wins)
            row['wins_'+mode+str(h)]=sum(v>0 for v in wins)
    rows.append(row)
for m in ['slot','add','cell']:
    pos=[c for c in by if all(keys[h,c,'B_'+m]>keys[h,c,'I_'+m] for h in [30,60])]
    print(m,len(pos),sum(r[m+'30']>0 and r[m+'60']>0 for r in rows),[sum(r[m+str(h)]>0 for r in rows) for h in (30,60)])
rows.sort(key=lambda r:-r['slot30'])
with (root/'sectors.csv').open('w') as stream:
    writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
