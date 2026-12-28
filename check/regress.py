# Compares the C simulator with result files of the first Python version: python check/regress.py FOLDER_OF_PYTHON_VERSION
# That folder (results/test.csv, results/best.json, data/fc_*.npz) is not in this repository; regression.txt holds the output.
import sys,time; import os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','src'))
import numpy as np, pandas as pd, sim, run
import os; V=sys.argv[1].rstrip('/')+'/'
t=pd.read_csv(V+'results/test.csv'); import json; best=json.load(open(V+'results/best.json'))
for tr in('BLUE','HPC2N','CTC','SP2','PIK'):
    z=np.load(V+f'data/fc_{tr}.npz'); run.FC[tr]=dict(P=z['P'],Y=z['Y'],R=z['Y'],sig=z['sig'])
    for wk in(28,45):
        for lab,m,p,info,W in(('always','always',None,'lstm',10),('timeout','timeout',best[f'10|{tr}|timeout'],'lstm',10),('reactive','reactive',best[f'10|{tr}|reactive'],'lstm',10),('mpc','mpc',best[f'10|{tr}|mpc'],'lstm',10),('mpc_perfect','mpc',best[f'20|{tr}|mpc_perfect'],'perfect',20),('reactive_fcfs','reactive',best[f'3|{tr}|reactive'],'lstm',3)):
            a=time.time(); r=run.episode(tr,wk,m,p,info,wake=W,carry=False,order='fcfs' if 'fcfs' in lab else 'sjf'); a=time.time()-a
            o=t[(t.label==lab)&(t.wake==W)&(t.trace==tr)&(t.week==wk)].iloc[0]
            print(tr,wk,lab,W,'%.2fs'%a,'dE%% %.4f'%(100*(r['energy']/o.energy-1)),'late %.3f/%.3f'%(r['L10'],o.viol),'migr',int(r['migr']),o.migr,'wakes',int(r['wakes']),o.wakes,'tv',int(r['tviol']),o.tviol,'rmse %.5f/%.5f'%(r['ope_rmse'],o.ope_rmse),flush=True)
