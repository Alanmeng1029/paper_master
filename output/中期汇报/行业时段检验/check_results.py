"""Cross-check all displayed differences against the scoring and coverage tables."""
from pathlib import Path
import csv
from statistics import mean
root=Path(__file__).resolve().parent
def read(file):
    with file.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
scores={(r['h'],r['metric'],r['model']):float(r['loss']) for r in read(root/'scores.csv')}
for r in read(root.parents[1]/'本地补实验_20261217/slot_scores.csv'):
    assert abs(scores[r['horizon'],r['metric'],r['model']]-float(r['loss']))<1e-12
for r in read(root/'tests.csv'):
    a,b=r['pair'].split('->')
    def gain(suffix):
        return scores[r['h'],r['metric'],a+'_'+suffix]-scores[r['h'],r['metric'],b+'_'+suffix]
    k=r['test']
    expected=gain('cell')-gain(k.split('_')[-1]) if k.startswith('change') else gain(k)
    assert abs(expected-float(r['improvement']))<1e-12
for h in ['30','60']:
    for mode in ['slot','add','cell']:
        rows=read(root/'sectors.csv')
        assert len(rows)==15 and sum(int(r['n']) for r in rows)==69
        x=sum(float(r[mode+h])*int(r['n']) for r in rows)/69
        assert abs(x-(scores[h,'qlike','B_'+mode]-scores[h,'qlike','I_'+mode]))<1e-12
print('passed',len(scores),len(read(root/'tests.csv')))
