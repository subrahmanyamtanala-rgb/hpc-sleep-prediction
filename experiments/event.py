"""Robustness test, designed after the main results were known: every controller wakes hosts in the minute in which a job has to wait.
python experiments/event.py run     (30 min on two cores; writes results/event.csv)
python experiments/event.py         (statistics and LaTeX table from results/event.csv)"""
import sys,os,json; os.environ['SIM_EVENT']='1'; sys.path[:0]=['src','experiments']; import numpy as np,pandas as pd
from scipy import stats
F=['BLUE','HPC2N','SP2','PIK','ANL']; GG=(5,6,10,11,20,21,30,31); R=(0,.0125,.025,.0375,.05,.075,.1,.125,.15,.2,.25,.3); RH=(0,.25,.5,1,1.5,2,3); ix=['trace','week']
def job(j):
    from run import episode
    S,tr,w,W=j; o=[]; C=[('reactive','reactive',a,'none') for a in R]+[(l,'mpc',(a,b),f) for l,f in(('mpc','lstm'),('mpc_perfect','perfect')) for a in RH for b in(3,10)]+([('always','always',None,'none')] if W==10 else [])
    for l,m,p,f in C: r=episode(tr,w,m,p,f,G=GG,wake=W); o.append(dict(split=S,label=l,par=json.dumps(p),wake=W,trace=tr,week=w,**{k:v for k,v in r.items() if k[0]!='d'}))
    return o
def ci(z): L=np.array([z.loc[f].mean() for f in F]); h=stats.t.ppf(.975,4)*L.std(ddof=1)/5**.5; return L.mean(),L.mean()-h,L.mean()+h,int((L<0).sum()),L
if __name__=='__main__' and sys.argv[1:]==['run']:
    from multiprocessing import Pool; from sim import TUNE,TEST
    J=[(S,t,w,W) for S,D in(('tune',TUNE),('test',TEST)) for i in range(12) for t in F for w in D[t][i:i+1] for W in(3,10,20)]
    with Pool(2) as P: pd.DataFrame([r for o in P.imap_unordered(job,J) for r in o]).to_csv('results/event.csv',index=False)
elif __name__=='__main__':
    e=pd.read_csv('results/event.csv'); r0=e[e.label=='always'].set_index(['split']+ix).energy; e['E']=100*e.energy/r0.reindex(pd.MultiIndex.from_frame(e[['split']+ix])).values
    T=pd.read_csv('results/test.csv'); best=json.load(open('results/best.json')); ref=T[T.label=='always'].set_index(ix).energy
    def sel(l,W,G):
        o=[]
        for t in F: q=e[(e.label==l)&(e.wake==W)&(e.trace==t)]; j=q.E+2*q[f'L{G}']; p=j[q.split=='tune'].groupby(q.par).mean().idxmin(); d=q[(q.split=='test')&(q.par==p)].set_index(ix); o.append(d.assign(J=d.E+2*d[f'L{G}'],L=d[f'L{G}'],p=float(p) if l=='reactive' else 0))
        return pd.concat(o)
    sg=lambda x:('$-$' if round(x,1)<0 else '')+f'{abs(round(x,1)):.1f}'; H={}; tab=''
    for l,n in(('mpc_perfect','Perfect'),('mpc','LSTM forecast')):
        for W in(3,10,20):
            c=[]
            for G in GG:
                m,a,b,k,L=ci(sel(l,W,G).J-sel('reactive',W,G).J); H[l,W,G]=L; print(l,W,G,'%.2f [%.2f, %.2f] %d'%(m,a,b,k),L.round(2))
                if G in(5,10,20,30): x=sg(m); c.append((f'\\textbf{{{x}}}' if W>=G else x)+f' [{sg(a)}, {sg(b)}] {k}/5')
            tab+=f"{n if W==3 else ''} & {W} & "+' & '.join(c)+'\\\\\n'
        if l=='mpc_perfect': tab+='\\addlinespace\n'
        P=[(W,G) for W in(3,10,20) for G in(5,10,20,30)]; A=np.mean([H[l,W,G] for W,G in P if W>=G],0); B=np.mean([H[l,W,G] for W,G in P if W<G],0); D=A-B; h=stats.t.ppf(.975,4)*D.std(ddof=1)/5**.5; print(l,'W>=G %.2f W<G %.2f diff %.2f [%.2f, %.2f]'%(A.mean(),B.mean(),D.mean(),D.mean()-h,D.mean()+h),D.round(2))
    for W in(3,10,20):
        for G in(5,10,20,30):
            o=pd.concat([T[(T.label=='reactive')&(T.wake==W)&(T.trace==t)&(T.par==json.dumps(best[f'{W}|{G}|{t}|reactive']))].set_index(ix) for t in F]); a=sel('reactive',W,G); m,lo,hi,k,L=ci(a.J-(100*o.energy/ref.loc[o.index]+2*o[f'L{G}'])); print('reactive at once - every 5 min',W,G,'%.2f [%.2f, %.2f] %d'%(m,lo,hi,k),'reserve',sorted(set(a.p)))
    print(tab)
