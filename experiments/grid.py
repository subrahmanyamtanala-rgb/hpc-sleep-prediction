"""Runs the full parameter grid on the tuning or the test weeks: python experiments/grid.py tune|test"""
import sys,os; sys.path[:0]=['src']; from run import *; from multiprocessing import Pool; import csv,json
R=(0,.0125,.025,.0375,.05,.075,.1,.125,.15,.2,.25,.3); T=(5,15,30,60,120,240,480); RH=(0,.25,.5,1,1.5,2,3); MU=(1,3,10,30)
def cases():
    yield 'always','always',None,'none',{}
    for a in T: yield 'timeout','timeout',a,'none',{}
    for a in R: yield 'reactive','reactive',a,'none',{}
    for f,l in(('lstm','fcrule'),('arrivals','fcrule_arr')):
        for a in R: yield l,'fcrule',a,f,{}
    for h in(.7,.8,.9,1.): yield 'pabfd','reactive',0.,'none',dict(rank='pabfd',thr=h)
    for f,l in(('lstm','mpc'),('none','mpc_none'),('arrivals','mpc_arr'),('perfect','mpc_perfect')):
        for a in RH:
            for b in MU: yield l,'mpc',(a,b),f,{}
def job(j):
    tr,w,W=j; o=[]
    for l,m,p,f,k in cases():
        if l=='always' and W!=10: continue                 # does not depend on W
        r=episode(tr,w,m,p,f,wake=W,**k); par=k['thr'] if l=='pabfd' else p; o.append(dict(label=l,par=json.dumps(par),wake=W,trace=tr,week=w,**{k:v for k,v in r.items() if k[0]!='d'}))
    if len(o): b=f'timeout' ; r=episode(tr,w,'timeout',1.4*W,wake=W); o.append(dict(label='breakeven',par=json.dumps(1.4*W),wake=W,trace=tr,week=w,**{k:v for k,v in r.items() if k[0]!='d'}))
    return o
if __name__=='__main__':
    S={'tune':TUNE,'test':TEST}[sys.argv[1]]; J=[(tr,w,W) for i in range(12) for tr in LOGS for w in S[tr][i:i+1] for W in(3,10,20)]
    with Pool(2) as P,open(f'results/{sys.argv[1]}.csv','w') as g:
        c=None
        for i,o in enumerate(P.imap_unordered(job,J)):
            if c is None: c=csv.DictWriter(g,o[0].keys()); c.writeheader()
            c.writerows(o); g.flush(); print(i+1,len(J),flush=True)
