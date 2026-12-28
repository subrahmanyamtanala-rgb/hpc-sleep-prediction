"""Minute-resolution simulator of a virtualised HPC cluster (jobs = gangs of 1-core VMs)."""
import numpy as np, os
DATA=os.path.join(os.path.dirname(__file__),'..','data')
TRACES={'BLUE':('SDSC-BLUE-2000-4.2-cln.swf',1152),'HPC2N':('HPC2N-2002-2.2-cln.swf',240),
        'CTC':('CTC-SP2-1996-3.1-cln.swf',338),
        'SP2':('SDSC-SP2-1998-4.2-cln.swf',128),'PIK':('PIK-IPLEX-2009-1.swf',2560)}
TRAIN=list(range(4,24)); VAL=list(range(24,28)); TEST=list(range(28,36))+list(range(44,48))   # weeks 36-43 were examined in a first version of the study and are excluded
WEEK=7*1440; WARM=1440
# SPECpower tables as published in CloudSim (0..100 % load, W)
SPEC={'X5675':(12,[58.4,98,109,118,128,140,153,170,189,205,222]),
      'X5670':(12,[66,107,120,131,143,156,173,191,211,229,247]),
      'X3470':(4,[41.6,46.7,52.3,57.9,65.4,73,80.7,89.5,99.6,105,113])}
MIX=(0.4,0.4,0.2)          # share of cores per type
PSLEEP=6.0; TMAX=41.0; DTH=18.0; CTRL=5; VM_GB=4.0; BW=1.25; SIG=2.0
T_MIG=1.3*VM_GB/BW/60       # min, live-migration duration per VM

def load(trace):
    f,procs=TRACES[trace]; npz=os.path.join(DATA,trace+'.npz')
    if os.path.exists(npz): z=np.load(npz); return {k:z[k] for k in z},procs
    a=np.loadtxt(os.path.join(DATA,f),comments=';')
    p=np.where(a[:,4]>0,a[:,4],a[:,7]); ok=(a[:,3]>0)&(p>0); a=a[ok]; p=p[ok]
    run=np.maximum(a[:,3]/60,1/60.); req=np.where(a[:,8]>0,a[:,8]/60,run)
    d=dict(sub=a[:,1]/60,run=run,p=p.astype(int),req=np.maximum(req,run),user=a[:,11].astype(int),done=(a[:,1]+np.maximum(a[:,2],0)+a[:,3])/60)
    np.savez(npz,**d); return d,procs

class Sim:
    """cap_factor: installed cores / trace machine cores."""
    def __init__(s,trace,week,cap_factor=1.5,seed=0,order='fcfs',thermal=True,ope=True,consolidate=True,
                 days=8,drift=1.0,wake=3,nm=0.,shape=.1,idlef=1.,kappa=3.0,marg=0.03,buf=0.,th0=1.,sigt=SIG,heavy=False,rate=1.,tauf=1.,rerr=0.,rank='type',thr=1.):
        d,procs=load(trace); s.trace=trace; s.order=order; s.thermal=thermal; s.ope=ope; s.cons=consolidate
        s.lim=TMAX-buf; s.sigt=sigt; s.heavy=heavy; s.rate=rate; s.rk=rank; s.thr=thr; s.kappa=kappa; s.marg=marg; s.W=wake; s.nm=nm; s.t0=(week*7-1)*1440; s.T=days*1440   # one warm-up day before the week
        m=(d['sub']>=s.t0)&(d['sub']<s.t0+s.T)
        s.sub=d['sub'][m]-s.t0; s.run=d['run'][m]; s.p=d['p'][m]; s.req=d['req'][m]; s.est=s.req.copy(); s.user=d['user'][m]; s.hist={}
        h0=np.flatnonzero((d['done']<=s.t0)&(d['done']>s.t0-90*1440)); h0=h0[np.argsort(d['done'][h0])]
        for u,r in zip(d['user'][h0],d['run'][h0]): s.hist.setdefault(int(u),[]).append(r)
        cores=procs*cap_factor; rng=np.random.default_rng(1000*week+seed+7)
        n=[int(round(cores*f/SPEC[k][0])) for f,k in zip(MIX,SPEC)]
        s.type=np.repeat(np.arange(3),n); N=s.N=len(s.type); s.ntype=np.array(n)
        s.cores=np.array([v[0] for v in SPEC.values()])[s.type]
        tab=np.zeros((N,13))
        for i,ty in enumerate(s.type):
            c,w=list(SPEC.values())[ty]; tab[i,:c+1]=np.interp(np.arange(c+1)/c,np.linspace(0,1,11),w); tab[i,c+1:]=w[-1]
        s.idle=tab[:,0]*idlef; s.dP=tab-tab[:,:1]; s.pmax=s.idle+s.dP.max(1)
        ul=np.minimum(np.arange(13)[None]/s.cores[:,None],1); s.dPt=s.dP*(1+np.random.default_rng(99+week).uniform(-shape,shape,(N,1))*4*ul*(1-ul))  # plant curve; controllers know dP only
        s.R=DTH/s.pmax; s.Rt=s.R*(1+np.random.default_rng(7+week).uniform(-rerr,rerr,N)); s.tau=tauf*np.array([4.,4.,3.])[s.type]      # min
        s.off=rng.uniform(0,4,N); s.phase=rng.uniform(0,2*np.pi,N)
        s.g0=1+rng.normal(0,.05,N)*drift; s.ga=.06*drift; s.rng=rng
        s.used=np.zeros(N,int); s.state=np.ones(N,int); s.wake=np.zeros(N)
        s.temp=20+s.off+s.R*s.idle; s.th=np.full(N,float(th0)); s.J=np.full(N,1/.1**2); s.pu=np.zeros(N)
        s.lam=np.ones(N); s.jobs={}; s.q=[]; s.nxt=0; s.t=0
        s.n=len(s.sub); s.start=np.full(s.n,np.inf); s.end=np.full(s.n,np.inf)
        s.allow=np.maximum(10,.5*s.run); s.hostrank=np.array([0,1,2])[s.type]
        s.E=0.; s.Emig=0.; s.nmig=0; s.nwake=0; s.tviol=0; s.tpeak=0; s.idles=np.zeros(N); s.viol=np.zeros(s.n,bool)
        s.therr=[]; s.stepE=0; s.stepV=0; s.awk=0; s.hm=0; s.vrun=np.zeros(N); s.vlen=[]; s.vex=[]; s.vh=np.zeros(N,bool); s.slp=np.zeros(N); s.ld=np.full(N,99); s.rec=[]; s.jump=[]; s.set_caps()
    def gain(s): return s.g0+s.ga*np.sin(2*np.pi*(s.t+s.t0)*s.rate/2880+s.phase)
    def tin(s): return 20+s.off+1.0*np.sin(2*np.pi*((s.t+s.t0)%1440)/1440-np.pi/2)
    def set_caps(s):
        if not s.thermal: s.cap=s.cores.copy(); return
        if s.ope=='known':
            Ts=21+s.off+s.R*s.idle; ok=(Ts[:,None]+s.R[:,None]*(s.gain()+.01)[:,None]*s.dPt<=s.lim)&(np.arange(13)[None]<=s.cores[:,None])
            s.cap=np.where(ok,np.arange(13)[None],0).max(1); return
        th=s.th+(s.kappa*SIG/np.sqrt(s.J)+s.marg) if s.ope else np.full(s.N,1+s.nm)
        Ts=20+s.off+1.0+s.R*0+ (s.R*s.idle)
        ok=(Ts[:,None]+(s.R*th)[:,None]*s.dP<=s.lim)&(np.arange(13)[None]<=s.cores[:,None])
        s.cap=np.where(ok,np.arange(13)[None],0).max(1)
        if s.thr<1: s.cap=np.minimum(s.cap,np.floor(s.thr*s.cores+1e-9).astype(int))
    def free(s): return np.where(s.state==1,np.maximum(s.cap-s.used,0),0)
    def rank(s,f):
        if s.rk=='pabfd':                                  # least increase in modelled power per added VM, then fullest
            u=np.minimum(s.used+1,s.cores); ix=np.arange(s.N); return np.lexsort((-s.used,s.dP[ix,u]-s.dP[ix,u-1]+(s.used==0)*0.))
        return np.lexsort((-s.used,s.hostrank)) # efficient type first, fullest first
    def place(s,j,f):
        need=s.p[j]; o=s.rank(f); ff=f[o]; c=np.cumsum(ff); k=np.searchsorted(c,need)
        a=ff[:k+1].copy(); a[k]-=c[k]-need; h=o[:k+1]; m=a>0; h=h[m]; a=a[m]
        s.used[h]+=a; f[h]-=a; s.jobs[j]=[h,a]; s.start[j]=s.t; s.end[j]=s.t+s.run[j]
    def schedule(s):
        if not s.q: return
        if s.order=='ljf': s.q.sort(key=lambda j:(-s.p[j],s.sub[j]))
        if s.order=='sjf': s.q.sort(key=lambda j:(s.p[j],s.sub[j]))
        f=s.free(); F=int(f.sum()); q=s.q; i=0
        while i<len(q) and s.p[q[i]]<=F: s.place(q[i],f); F-=s.p[q[i]]; i+=1
        q=s.q=q[i:]
        if not q or F<=0: return
        need=s.p[q[0]]                                     # EASY reservation for the head job
        r=sorted((max(s.start[j]+s.req[j],s.t+1),s.p[j]) for j in s.jobs); c=F; sh=np.inf; ex=F
        for e,pp in r:
            c+=pp
            if c>=need: sh=e; ex=c-need; break
        keep=[q[0]]
        for j in q[1:]:
            if F>0 and s.p[j]<=F and (s.t+s.req[j]<=sh or s.p[j]<=ex):
                if s.t+s.req[j]>sh: ex-=s.p[j]
                s.place(j,f); F-=s.p[j]
            else: keep.append(j)
        s.q=keep
    def move(s,i,f):
        """empty host i by live migration into free slots f (i excluded)"""
        js=[j for j,(h,a) in s.jobs.items() if i in h]; o=s.rank(f)
        for j in js:
            h,a=s.jobs[j]; m=dict(zip(h.tolist(),a.tolist())); k=m.pop(i)
            s.nmig+=k*(s.t>=WARM); e=k*T_MIG*60*2*14/3.6e6; s.E+=e*(s.t>=WARM); s.stepE+=e; s.end[j]+=T_MIG
            for x in o:
                if k==0: break
                g=min(k,f[x])
                if g>0: m[int(x)]=m.get(int(x),0)+g; f[x]-=g; s.used[x]+=g; k-=g
            s.jobs[j]=[np.array(list(m)),np.array(list(m.values()))]
        s.used[i]=0
    def apply_capacity(s,target):
        """wake/sleep hosts so that usable awake cores approach `target`"""
        on=s.state>0; C=s.cap[on].sum()
        if C<target:
            sl=np.flatnonzero((s.state==0)&(s.cap>0)); sl=sl[np.lexsort((-s.cap[sl],s.hostrank[sl]))]
            for i in sl:
                if C>=target: break
                s.state[i]=2; s.wake[i]=s.t+s.W; C+=s.cap[i]; s.nwake+=int(s.t>=WARM)
            return
        aw=np.flatnonzero(s.state==1); aw=aw[np.lexsort((-s.hostrank[aw],s.used[aw]/s.cores[aw]))]
        f=s.free()
        for i in aw:
            if C-s.cap[i]<target: continue
            if s.used[i]>0:
                if not s.cons: continue
                fi=f[i]; f[i]=0
                if f.sum()<s.used[i]: f[i]=fi; continue
                s.move(i,f)
            f[i]=0; s.state[i]=0; C-=s.cap[i]
    def timeout(s,tau):
        """wake on demand; sleep hosts that have been empty for tau minutes"""
        r,q=s.demand(); need=r+q; on=s.state>0
        if s.cap[on].sum()<need: s.apply_capacity(need); return
        C=s.cap[on].sum()
        for i in np.flatnonzero((s.state==1)&(s.used==0)&(s.idles>=tau)):
            if C-s.cap[i]>=need: s.state[i]=0; C-=s.cap[i]
    def demand(s): return sum(s.p[j] for j in s.jobs),sum(s.p[j] for j in s.q)
    def advance(s):
        """simulate CTRL minutes"""
        s.stepE=0.; s.stepV=0
        for _ in range(CTRL):
            s.state[(s.state==2)&(s.wake<=s.t)]=1
            for j in [j for j in s.jobs if s.end[j]<=s.t]:
                h,a=s.jobs.pop(j); s.used[h]-=a; s.hist.setdefault(int(s.user[j]),[]).append(s.run[j])
            while s.nxt<s.n and s.sub[s.nxt]<=s.t:
                h=s.hist.get(int(s.user[s.nxt]),[])[-2:]; s.est[s.nxt]=max(1,min(s.req[s.nxt],np.mean(h)) if h else s.req[s.nxt]); s.q.append(s.nxt); s.nxt+=1
            s.schedule()
            g=s.gain(); ix=np.arange(s.N); dp=s.dP[ix,s.used]; dpt=s.dPt[ix,s.used]
            P=np.where(s.state==1,s.idle+g*dpt,np.where(s.state==2,.5*(s.idle+s.pmax),PSLEEP))   # boot power: mid-range
            s.idles=np.where((s.state==1)&(s.used==0),s.idles+1,0)
            s.temp+=(s.tin()+s.Rt*P-s.temp)/s.tau; e=P.sum()/6e4; s.stepE+=e
            for j in s.q:
                if not s.viol[j] and s.t-s.sub[j]>s.allow[j]:
                    s.viol[j]=True; s.stepV+=1
            if s.t>=WARM:
                s.E+=e; v=s.temp>TMAX; s.tviol+=int(v.sum()); s.vh|=v; s.vex+=(s.temp[v]-TMAX).tolist(); en=(~v)&(s.vrun>0); s.vlen+=s.vrun[en].tolist(); s.vrun=np.where(v,s.vrun+1,0); s.tpeak=max(s.tpeak,s.temp.max()); s.awk+=s.cores[s.state>0].sum(); s.hm+=int((s.state>0).sum())
            # scalar variable-forgetting RLS on the dynamic-power gain
            m=(s.state==1)&(dp>0)
            nz=s.sigt*s.rng.standard_t(3,s.N)/3**.5 if s.heavy else np.clip(s.rng.normal(0,s.sigt,s.N),-3*s.sigt,3*s.sigt); y=P-s.idle+nz; u=s.used/s.cores
            er=lambda: np.abs(s.th*dp/np.maximum(dpt,1)-g)
            s.slp=np.where(s.state==0,s.slp+1,s.slp); s.ld=np.where(s.state==0,0,s.ld); fr=m&(s.ld==0)&(s.t>=WARM)
            if fr.any(): s.rec+=[(a,0,b) for a,b in zip(s.slp[fr],er()[fr])]
            s.slp=np.where((s.state==1)&(s.ld>=15),0,s.slp); s.ld=np.where(m,s.ld+1,s.ld); jm=m&(np.abs(u-s.pu)>.5)&(s.t>=WARM)
            lam=.99-.04*(1-np.exp(-5*np.abs(u-s.pu))); s.pu=u
            Jn=lam*s.J+dp**2; s.th=np.where(m,s.th+dp*(y-dp*s.th)/Jn,s.th); s.J=np.where(m,Jn,s.J)
            if s.t>=WARM:
                for q in(1,2,5,15):
                    f2=m&(s.ld==q)
                    if f2.any(): s.rec+=[(a,q,b) for a,b in zip(s.slp[f2],er()[f2])]
                if jm.any(): s.jump+=er()[jm].tolist()
            if s.t>=WARM and s.t%60==0 and m.any(): s.therr.append((np.sqrt(np.mean((s.th*dp/np.maximum(dpt,1)-g)[m]**2)),np.sqrt(np.mean((dp/np.maximum(dpt,1)-g)[m]**2))))
            s.t+=1
        s.set_caps()
        if s.thermal:                                        # relieve hosts above their cap
            for i in np.flatnonzero((s.state==1)&(s.used>s.cap)):
                f=s.free(); f[i]=0
                js=[j for j,(h,a) in s.jobs.items() if i in h]
                for j in js:
                    x=s.used[i]-s.cap[i]
                    if x<=0 or f.sum()<=0: break
                    h,a=s.jobs[j]; mm=dict(zip(h.tolist(),a.tolist())); k=min(int(min(x,mm[i])),int(f.sum())); mm[i]-=k
                    if mm[i]==0: del mm[i]
                    s.used[i]-=k; s.nmig+=k*(s.t>=WARM); e=k*T_MIG*60*2*14/3.6e6; s.E+=e*(s.t>=WARM); s.end[j]+=T_MIG
                    for b in s.rank(f):
                        if k==0: break
                        gk=int(min(k,f[b]))
                        if gk>0: mm[int(b)]=mm.get(int(b),0)+gk; f[b]-=gk; s.used[b]+=gk; k-=gk
                    s.jobs[j]=[np.array(list(mm)),np.array(list(mm.values()))]
    def done(s): return s.t>=s.T
    def metrics(s):
        m=(s.sub>=WARM)&(s.sub<s.T); w=np.where(np.isfinite(s.start),s.start,s.t)-s.sub; w=np.maximum(w,0)
        v=(w>s.allow)[m]; bs=np.maximum((w+s.run)/np.maximum(s.run,10),1)[m]; te=np.array(s.therr) if s.therr else np.zeros((1,2))
        return dict(energy=s.E,viol=100*v.mean(),wait=w[m].mean(),bsld=bs.mean(),migr=s.nmig,wakes=s.nwake,
            tviol=s.tviol,tpeak=s.tpeak,vhosts=100*s.vh.mean(),vevents=len(s.vlen),vlenmax=max(s.vlen+[s.vrun.max()]),vlenmean=np.mean(s.vlen) if s.vlen else 0.,vex95=np.percentile(s.vex,95) if s.vex else 0.,vover05=float((np.array(s.vex)>.5).sum()),hostmin=s.hm,jobs=int(m.sum()),ope_rmse=te[:,0].mean(),nom_rmse=te[:,1].mean(),
            awake=100*s.awk/((s.T-WARM)*s.cores.sum()),util=100*(s.p*s.run)[m].sum()/((s.T-WARM)*s.cores.sum()))
