"""Secondary analyses on the test weeks at W = 10, G = 10, with the settings chosen on the tuning weeks"""
import sys; sys.path[:0]=['src']; from run import *; from multiprocessing import Pool; import json,csv,os
best=json.load(open('results/best.json')); W=10; b=lambda tr,l:best[f'{W}|10|{tr}|{l}']
MAIN=(('always','always','none'),('timeout','timeout','none'),('reactive','reactive','none'),('mpc','mpc','lstm'),('mpc_perfect','mpc','perfect'))
V={'cap1.25':dict(cap_factor=1.25),'cap2':dict(cap_factor=2.),'idle0.5':dict(idlef=.5),'fcfs':dict(order='fcfs'),'nocarry':dict(carry=False),'slp2':dict(slp=2),'slp5':dict(slp=5),'nomig':dict(consolidate=False)}
S=dict(base={},buf05=dict(buf=.5),buf1=dict(buf=1.),buf15=dict(buf=1.5),init08=dict(th0=.8),init12=dict(th0=1.2),noise5=dict(sigt=5.),noise10=dict(sigt=10.),heavy=dict(heavy=True),rate4=dict(rate=4.),rate12=dict(rate=12.),drift2=dict(drift=2.),shape2=dict(shape=.2),shape3=dict(shape=.3),tau05=dict(tauf=.5),tau3=dict(tauf=3.),rerr5=dict(rerr=.05),rerr10=dict(rerr=.1),stress=dict(shape=.2,drift=2.,sigt=5.,rerr=.05),none=dict(thermal=False),known=dict(ope='known'))
for m in(0,.05,.1,.15,.2): S[f'fixed{int(100*m)}']=dict(ope=False,nm=m)
for n in('rerr5','rerr10','stress'):
    for q in(1.,2.): S[f'{n}+buf{q:g}']=dict(S[n],buf=q)
S['stress_fixed20']=dict(S['stress'],ope=False,nm=.2); S['rerr5_fixed20']=dict(rerr=.05,ope=False,nm=.2)
def job(j):
    tr,w=j; o=[]
    for v,k in V.items():
        for l,m,f in MAIN: o.append(dict(kind='sens',label=f'{l}@{v}',trace=tr,week=w,**episode(tr,w,m,None if l=='always' else b(tr,l),f,wake=W,**k)))
    for n,k in S.items(): o.append(dict(kind='thermal',label=n,trace=tr,week=w,**episode(tr,w,'reactive',b(tr,'reactive'),'none',wake=W,**k)))
    o.append(dict(kind='thermal',label='always_nothermal',trace=tr,week=w,**episode(tr,w,'always',None,'none',wake=W,thermal=False)))
    if all(os.path.exists(f'results/pi_{m}_{tr}_{sd}.pt') for m in('sac','sacmpc') for sd in range(3)):
        import torch; from sac import Actor,evaluate
        for m,l in(('sac','reactive'),('sacmpc','mpc')):
            for sd in range(3): n=Actor(); n.load_state_dict(torch.load(f'results/pi_{m}_{tr}_{sd}.pt')); o.append(dict(kind='sac',label=f'{m}|{sd}',trace=tr,week=w,**evaluate(n,tr,w,m,b(tr,l))))
    return o
if __name__=='__main__':
    with Pool(2) as P: R=[r for o in P.imap_unordered(job,[(t,w) for i in range(12) for t in LOGS for w in TEST[t][i:i+1]]) for r in o]
    with open('results/extra.csv','w') as g: c=csv.DictWriter(g,R[0].keys()); c.writeheader(); c.writerows(R)
    print('done',len(R))
