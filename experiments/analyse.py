"""All statistics of the paper. Writes results/stats.csv, results/summary.csv, results/analysis.txt (stdout)"""
import pandas as pd,numpy as np,json
from scipy import stats
F=['BLUE','HPC2N','SP2','PIK','ANL']; WS=(3,10,20); GS=(5,10,20,30); ix=['trace','week']; best=json.load(open('results/best.json')); T=pd.read_csv('results/test.csv')
ref=T[T.label=='always'].set_index(ix).energy; T['erel']=100*T.energy/ref.reindex(pd.MultiIndex.from_frame(T[ix])).values; IDX={k:v.set_index(ix) for k,v in T.groupby(['label','par','wake'])}
def tuned(l,W,G):
    """weekly results of a method at its tuned settings"""
    o=[]
    for t in F+['CTC']:
        if l=='always': d=T[(T.label==l)&(T.trace==t)].set_index(ix)
        else:
            p=json.dumps(1.4*W) if l=='breakeven' else json.dumps(best[f'{W}|{G}|{t}|{l}']); d=IDX[(l,p,W)].loc[[t]]
        o.append(d)
    d=pd.concat(o); d=d.assign(L=d[f'L{G}']); return d.assign(J=d.erel+2*d.L)
out=[]; rng=np.random.default_rng(1)
def ci(z,name=None,show=True):
    """z: weekly paired differences; t interval over log means, two-level bootstrap"""
    z=np.array([z.loc[f].sort_index().values for f in F]); assert z.shape==(5,12) and np.isfinite(z).all(); L=z.mean(1); h=stats.t.ppf(.975,4)*L.std(ddof=1)/5**.5; w=rng.integers(0,12,(10000,5,12)); g=rng.integers(0,5,(10000,5)); bs=z[g[:,:,None],w].mean((1,2)); r=dict(name=name,diff=L.mean(),lo=L.mean()-h,hi=L.mean()+h,blo=np.percentile(bs,2.5),bhi=np.percentile(bs,97.5),neg=int((L<0).sum()),**{f:x for f,x in zip(F,L)}); out.append(r)
    if show: print('%-46s %6.2f t[%.2f, %.2f] boot[%.2f, %.2f] logs<0 %d  %s'%(name,r['diff'],r['lo'],r['hi'],r['blo'],r['bhi'],r['neg'],L.round(1)))
    return r
if __name__=='__main__':
    M=['always','timeout','breakeven','reactive','pabfd','fcrule','fcrule_arr','mpc_none','mpc','mpc_arr','mpc_perfect']; S=[]
    for G in GS:
        for W in WS:
            for l in M: d=tuned(l,W,G); S.append(dict(G=G,W=W,label=l,**d.loc[F][['erel','L','J','wait','bsld','migr','wakes','tviol','tpeak','vevents']].groupby('trace').mean().mean().to_dict(),tpmax=d.loc[F].tpeak.max(),CTC_e=d.loc['CTC'].erel.mean(),CTC_L=d.loc['CTC'].L.mean(),CTC_J=d.loc['CTC'].J.mean()))
    S=pd.DataFrame(S); S.to_csv('results/summary.csv',index=False); pd.set_option('display.width',250); pd.set_option('display.max_columns',30); print(S[S.G==10].round(2).to_string()); print(ref.groupby('trace').mean().round(0).to_dict(),T[T.label=='always'].groupby('trace')[['jobs','util','hosts']].agg(['mean','sum']).round(1).to_string())
    c=lambda a,b,W,G,m='J':ci(tuned(a,W,G)[m]-tuned(b,W,G)[m],f'{a} - {b} | W{W} G{G} | {m}')
    print('\n== reference comparisons, G=10')
    for W in WS:
        for a,b in(('reactive','always'),('reactive','timeout'),('mpc','reactive'),('mpc','mpc_none'),('mpc_perfect','reactive'),('mpc_perfect','mpc'),('mpc_arr','reactive'),('mpc_arr','mpc_perfect'),('fcrule','reactive'),('fcrule_arr','reactive'),('pabfd','reactive'),('breakeven','reactive'),('mpc','timeout'),('mpc','always')):
            for m in('erel','L','J'): c(a,b,W,10,m)
    print('\n== value of information over W and G'); H={}
    for a in('mpc_perfect','mpc','mpc_none','mpc_arr'):
        for W in WS:
            for G in GS: r=c(a,'reactive',W,G); H[a,W,G]=np.array([r[f] for f in F])
    for a in('mpc_perfect','mpc'):
        A=np.mean([H[a,W,G] for W in WS for G in GS if W>=G],0); B=np.mean([H[a,W,G] for W in WS for G in GS if W<G],0); D=A-B; h=2.776*D.std(ddof=1)/5**.5; print('H2',a,'W>=G',A.mean().round(2),A.round(2),'W<G',B.mean().round(2),B.round(2),'diff %.2f [%.2f, %.2f]'%(D.mean(),D.mean()-h,D.mean()+h),D.round(2))
        for f,q in(('all',lambda W,G:True),('W/G<=.5',lambda W,G:W/G<=.5),('W/G .6-.7',lambda W,G:.5<W/G<1)): x=np.mean([H[a,W,G] for W in WS for G in GS if q(W,G)],0); print('   ',f,x.mean().round(2),x.round(2))
    print('\n== equal lateness, mu = 3')
    def curve(l,W,G,t,wk=None):
        d=T[(T.label==l)&(T.wake==W)&(T.trace==t)]; d=d[~d.label.str.startswith('mpc')|d.par.str.endswith(' 3]')]; g=d.groupby('par')[['erel',f'L{G}']].mean(); return g.erel.values,g[f'L{G}'].values
    def env(E,L,x): a=np.argsort(L); return np.interp(x,L[a],np.minimum.accumulate(E[a]))
    def eq(a,b,W,G):
        o=[]
        for t in F: E,L=curve(a,W,G,t); e,l=curve(b,W,G,t); x=np.linspace(max(L.min(),l.min()),min(L.max(),l.max()),60); o.append((env(E,L,x)-env(e,l,x)).mean())
        o=np.array(o); h=2.776*o.std(ddof=1)/5**.5; print('%-34s W%d G%d %.2f [%.2f, %.2f] %s'%(a+' - '+b,W,G,o.mean(),o.mean()-h,o.mean()+h,o.round(2))); out.append(dict(name=f'EQ {a} - {b} | W{W} G{G}',diff=o.mean(),lo=o.mean()-h,hi=o.mean()+h,neg=int((o<0).sum()),**dict(zip(F,o))))
    for W in WS:
        for G in GS:
            for a,b in(('mpc','reactive'),('mpc','mpc_none'),('mpc_none','reactive'),('mpc_perfect','reactive'),('mpc_perfect','mpc')): eq(a,b,W,G)
    print('\n== leave one log out, per log, CTC, hindsight')
    for W in WS:
        for a in('mpc','mpc_perfect'):
            z=(tuned(a,W,10).J-tuned('reactive',W,10).J).unstack().mean(axis=1); L=z[F].values; print(a,W,z.round(1).to_dict(),'LOO %.1f to %.1f'%tuple(np.sort([(L.sum()-x)/4 for x in L])[[0,-1]]))
        for l in('reactive','mpc_none','mpc','mpc_perfect'):
            q=T[(T.label==l)&(T.wake==W)]; J=(q.erel+2*q.L10).groupby([q.trace,q.par]).mean().unstack(); print('   regret of tuned settings',l,W,round(tuned(l,W,10).J.loc[F].groupby('trace').mean().mean()-J.loc[F].min(axis=1).mean(),2))
    print('\n== weight on lateness (retuned)'); tu=pd.read_csv('results/tune.csv'); r2=tu[tu.label=='always'].set_index(ix).energy; tu['erel']=100*tu.energy/r2.reindex(pd.MultiIndex.from_frame(tu[ix])).values
    for w in(.5,1,2,4,8):
        for W in WS:
            m={}
            for l in('reactive','mpc','mpc_perfect'):
                q=tu[(tu.label==l)&(tu.wake==W)]; J=(q.erel+w*q.L10).groupby([q.trace,q.par]).mean(); q2=T[(T.label==l)&(T.wake==W)]; J2=(q2.erel+w*q2.L10).groupby([q2.trace,q2.par]).mean(); m[l]=np.array([J2[t][J[t].idxmin()] for t in F])
            print(w,W,{l:round((m[l]-m['reactive']).mean(),2) for l in('mpc','mpc_perfect')},[int(((m[l]-m['reactive'])<0).sum()) for l in('mpc','mpc_perfect')])
    print('\n== secondary runs'); X=pd.read_csv('results/extra.csv'); X['L']=X.L10; s=X[X.kind=='sens'].copy(); s[['m','v']]=s.label.str.split('@',expand=True)
    for v,g in s.groupby('v'):
        a=g[g.m=='always'].set_index(ix).energy; q={m:x.set_index(ix).assign(e=lambda d:100*d.energy/a).assign(J=lambda d:d.e+2*d.L) for m,x in g.groupby('m')}; print(v,{m:(round(x.loc[F].e.mean(),1),round(x.loc[F].L.mean(),1),round(x.loc[F].J.mean(),1)) for m,x in q.items()}); [ci(q[m].J-q['reactive'].J,f'  {v} {m} - reactive J') for m in('mpc','mpc_perfect')]; ci(q['reactive'].e-100,f'  {v} reactive - always E')
    h=X[X.kind=='thermal'].copy(); h['e']=100*h.energy/ref.reindex(pd.MultiIndex.from_frame(h[ix])).values; f=h[h.trace.isin(F)]; q=f.groupby('label',sort=False).agg(e=('e','mean'),L=('L','mean'),tviol=('tviol','mean'),ev=('vevents','mean'),hosts=('vhosts','mean'),longest=('vlenmax','mean'),peak=('tpeak','max'),peakmean=('tpeak','mean'),rmse=('ope_rmse','mean'),nom=('nom_rmse','mean'),weeks=('tviol',lambda x:(x>0).sum())); print(q.round(2).to_string()); q.to_csv('results/thermal.csv')
    k=lambda l:h[h.label==l].set_index(ix)
    for a,b in(('base','fixed20'),('buf05','fixed20'),('buf05','base'),('base','known'),('base','none')):
        for m in('e','L'): ci(k(a)[m]-k(b)[m],f'thermal {a} - {b} {m}')
    z=f[f.label=='base'].sum(numeric_only=True); print('gain error after sleep <1h,1-6h,6-24h,>24h (first minute, after 15):',[[round((z[f'd{4*b+2*c}']/max(z[f'd{4*b+2*c+1}'],1))**.5,3) for c in(0,1)]+[int(z[f'd{4*b+1}'])] for b in range(4)],'jump',round((z.d16/z.d17)**.5,3))
    if (X.kind=='sac').any():
        print('\n== SAC'); s=X[X.kind=='sac'].copy(); s[['m','sd']]=s.label.str.split('|',expand=True); s['e']=100*s.energy/ref.reindex(pd.MultiIndex.from_frame(s[ix])).values; s['J']=s.e+2*s.L; print(s[s.trace.isin(F)].groupby(['m','trace','sd']).J.mean().unstack().round(1)); g=s.groupby(['m']+ix)[['e','L','J','wait','migr','wakes','tviol']].mean(); print(g.reset_index().query('trace in @F').groupby('m').mean(numeric_only=True).round(1).to_string())
        for m,b in(('sac','reactive'),('sacmpc','mpc')):
            for v in('e','L','J'): ci(g.loc[m][v]-tuned(b,10,10).rename(columns=dict(e='x',erel='e'))[v],f'{m} - {b} {v}')
        ci(g.loc['sacmpc'].J-tuned('reactive',10,10).J,'sacmpc - reactive J')
    pd.DataFrame(out).to_csv('results/stats.csv',index=False)
