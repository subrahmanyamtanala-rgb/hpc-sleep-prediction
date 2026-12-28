"""Chooses settings per wake-up time, grace period and log on the tuning weeks; writes results/best.json before any test run"""
import pandas as pd,json,hashlib
t=pd.read_csv('results/tune.csv'); ref=t[t.label=='always'].set_index(['trace','week']).energy; t['erel']=100*t.energy/ref.reindex(pd.MultiIndex.from_frame(t[['trace','week']])).values
best={}
for G in(5,10,20,30):
    m=(t.assign(J=t.erel+2*t[f'L{G}']).groupby(['wake','trace','label','par'],sort=False).J.mean())
    for (W,tr,l),x in m.groupby(level=[0,1,2],sort=False): best[f'{W}|{G}|{tr}|{l}']=json.loads(x.idxmin()[3])
json.dump(best,open('results/best.json','w'),indent=0); print(hashlib.sha256(open('results/best.json','rb').read()).hexdigest(),len(best))
