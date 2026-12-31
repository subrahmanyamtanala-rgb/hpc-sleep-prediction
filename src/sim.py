"""Set-up of one simulated trace-week and Python interface to the C simulator (sim.c)."""
import numpy as np, os, ctypes as ct
HERE=os.path.dirname(os.path.abspath(__file__)); DATA=os.path.join(HERE,'..','data'); K=12; CTRL=5; WEEK=7*1440; WARM=1440; NL=13
#        file, cores of the machine, cores per simulated VM, weeks: forecaster training, forecaster validation, tuning, test
L_=lambda a,b:list(range(a,b))
LOGS={'BLUE':('SDSC-BLUE-2000-4.2-cln.swf',1152,1,L_(4,24),L_(24,28),L_(24,36),L_(48,60)),
      'HPC2N':('HPC2N-2002-2.2-cln.swf',240,1,L_(4,24),L_(24,28),L_(24,36),L_(48,60)),
      'SP2':('SDSC-SP2-1998-4.2-cln.swf',128,1,L_(4,24),L_(24,28),L_(24,36),L_(48,60)),
      'PIK':('PIK-IPLEX-2009-1.swf',2560,1,L_(4,24),L_(24,28),L_(24,36),L_(48,60)),
      'ANL':('ANL-Intrepid-2009-1.swf',2560,64,L_(2,12),L_(12,15),L_(12,22),L_(22,34)),   # Blue Gene/P: one VM stands for 64 cores
      'CTC':('CTC-SP2-1996-3.1-cln.swf',338,1,L_(4,24),L_(24,28),L_(24,36),L_(36,48))}     # no unseen weeks: reported apart
FRESH=['BLUE','HPC2N','SP2','PIK','ANL']; NAME={'BLUE':'BLUE','HPC2N':'HPC2N','SP2':'SDSC SP2','PIK':'PIK','ANL':'ANL Intrepid','CTC':'CTC SP2'}
TRAIN,FVAL,TUNE,TEST=[{k:v[i] for k,v in LOGS.items()} for i in(3,4,5,6)]
SPEC={'X5675':(12,[58.4,98,109,118,128,140,153,170,189,205,222]),'X5670':(12,[66,107,120,131,143,156,173,191,211,229,247]),'X3470':(4,[41.6,46.7,52.3,57.9,65.4,73,80.7,89.5,99.6,105,113])}  # SPECpower tables as published in CloudSim (W)
MIX=(.4,.4,.2); DTH=18.; _D={}
def load(tr):
    if tr in _D: return _D[tr]
    f,procs,unit=LOGS[tr][:3]; npz=os.path.join(DATA,tr+'.npz')
    if os.path.exists(npz): z=np.load(npz); _D[tr]=({k:z[k] for k in z},procs); return _D[tr]
    a=np.loadtxt(os.path.join(DATA,f),comments=';'); p=np.where(a[:,4]>0,a[:,4],a[:,7]); ok=(a[:,3]>0)&(p>0); a=a[ok]; p=np.ceil(p[ok]/unit)
    run=np.maximum(a[:,3]/60,1/60.); req=np.where(a[:,8]>0,a[:,8]/60,run); u=np.unique(a[:,11],return_inverse=True)[1]
    d=dict(sub=a[:,1]/60,run=run,p=np.minimum(p,procs).astype(np.int32),req=np.maximum(req,run),user=u.astype(np.int32),st=(a[:,1]+np.maximum(a[:,2],0))/60)
    np.savez(npz,**d); _D[tr]=(d,procs); return _D[tr]
lib=ct.CDLL(os.path.join(HERE,'libsim_event.so' if os.environ.get('SIM_EVENT') else 'libsim.so')); P=ct.c_void_p; D=ct.c_double; I=ct.c_int
lib.create.restype=P; lib.create.argtypes=[P]*24
for n,a,r in(('destroy',[P],None),('apply_capacity',[P,D],None),('advance',[P],None),('timeout',[P,D],None),('mpc_init',[P,P],None),('mpc',[P,D,D,P,I],D),('capsum',[P],D),('obs',[P,P,P],None),('demand',[P,P,P],None),('results',[P,P,P],None),('episode',[P,I,D,D,P,I],None),('get',[P,I],D)): f=getattr(lib,n); f.argtypes=a; f.restype=r
ptr=lambda x:x.ctypes.data_as(P); _N={}
def noise(key,rng,T,N,sig,heavy):
    """sensor noise, cached for the current trace-week"""
    if key not in _N:
        _N.clear(); x=sig*rng.standard_t(3,(T,N))/3**.5 if heavy else np.clip(rng.normal(0,sig,(T,N)),-3*sig,3*sig); _N[key]=x
    return _N[key]
class Sim:
    def __init__(s,tr,week,wake=10,cap_factor=1.5,seed=0,order='sjf',thermal=True,ope=True,consolidate=True,days=8,drift=1.,nm=0.,shape=.1,idlef=1.,kappa=3.,marg=.03,buf=0.,th0=1.,sigt=2.,heavy=False,rate=1.,tauf=1.,rerr=0.,rank='type',thr=1.,carry=True,slp=0,grace=10.):
        d,procs=load(tr); s.t0=(week*7-1)*1440; s.T=T=days*1440; m=(d['sub']>=s.t0)&(d['sub']<s.t0+T); st=d['st']; done=st+d['run']
        sub,run,p,req,user=d['sub'][m]-s.t0,d['run'][m],d['p'][m],d['req'][m],d['user'][m]; runh=run
        if carry:                          # jobs that were running or queued in the log when the simulation starts
            i=np.flatnonzero((d['sub']<s.t0)&(done>s.t0+1)); el=np.maximum(s.t0-st[i],0); rem=d['run'][i]-el
            sub=np.r_[np.zeros(len(i)),sub]; run=np.r_[rem,run]; runh=np.r_[d['run'][i],runh]; p=np.r_[d['p'][i],p]; req=np.r_[np.maximum(d['req'][i]-el,rem),req]; user=np.r_[d['user'][i],user]
        nu=int(d['user'].max())+1; h1=np.full(nu,-1.); h2=np.full(nu,-1.); h=np.flatnonzero((done<=s.t0)&(done>s.t0-90*1440))
        for j in h[np.argsort(done[h],kind='stable')]: u=d['user'][j]; h1[u]=h2[u]; h2[u]=d['run'][j]
        rng=np.random.default_rng(1000*week+seed+7); n=[int(round(procs*cap_factor*f/SPEC[k][0])) for f,k in zip(MIX,SPEC)]; ty=np.repeat(np.arange(3),n); N=len(ty)
        cores=np.array([v[0] for v in SPEC.values()])[ty]; tb=np.zeros((3,NL))
        for i,(c,w) in enumerate(SPEC.values()): tb[i,:c+1]=np.interp(np.arange(c+1)/c,np.linspace(0,1,11),w); tb[i,c+1:]=w[-1]
        tab=tb[ty]; idle=tab[:,0]*idlef; dP=tab-tab[:,:1]; pmax=idle+dP.max(1); ul=np.minimum(np.arange(NL)[None]/cores[:,None],1)
        dPt=dP*(1+np.random.default_rng(99+week).uniform(-shape,shape,(N,1))*4*ul*(1-ul)); R=DTH/pmax; Rt=R*(1+np.random.default_rng(7+week).uniform(-rerr,rerr,N))
        off=rng.uniform(0,4,N); ph=rng.uniform(0,2*np.pi,N); g0=1+rng.normal(0,.05,N)*drift; nz=noise((tr,week,cap_factor,seed,sigt,heavy,T),rng,T,N,sigt,heavy)
        f8=lambda x:np.ascontiguousarray(x,np.float64); i4=lambda x:np.ascontiguousarray(x,np.int32)
        ip=i4([N,len(sub),T,WARM,wake,slp,order=='sjf',thermal,2 if ope=='known' else int(ope),consolidate,rank=='pabfd']+n); dp=f8([41.-buf,thr,kappa,marg,nm,s.t0,rate,.06*drift,th0])
        s.keep=[ip,dp,i4(ty),i4(cores),f8(idle),f8(pmax),f8(dP),f8(dPt),f8(R),f8(Rt),f8(tauf*np.array([4.,4.,3.])[ty]),f8(off),f8(ph),f8(g0),nz,f8(sub),f8(run),f8(runh),f8(req),f8(np.maximum(grace,.5*run)),i4(p),i4(user),f8(h1),f8(h2)]
        s.sub,s.run,s.p,s.N,s.cores,s.wake,s.tr=sub,run,p,N,cores.sum(),wake,tr; s.h=lib.create(*[ptr(x) for x in s.keep])
        s.idle,s.dPm=idle,dP.max(1)
    def __del__(s):
        if getattr(s,'h',None): lib.destroy(s.h); s.h=None
    def metrics(s,G=(5,10,20,30)):
        o=np.zeros(64); a=np.zeros(max(len(s.sub),1)); lib.results(s.h,ptr(o),ptr(a)); m=s.sub>=WARM; w=np.maximum(np.where(np.isfinite(a),a,s.T)-s.sub,0)[m]; run=s.run[m]
        r=dict(energy=o[0],migr=o[1],wakes=o[2],tviol=o[3],tpeak=o[4],vhosts=o[5],vevents=o[6],vlenmax=o[7],hostmin=o[8],ope_rmse=o[9],nom_rmse=o[10],wait=w.mean(),bsld=np.maximum((w+run)/np.maximum(run,10),1).mean(),jobs=int(m.sum()),util=100*(s.p*s.run)[m].sum()/((s.T-WARM)*s.cores),hosts=s.N)
        for g in G: r[f'L{g}']=100*(w>np.maximum(g,.5*run)).mean()
        for i in range(18): r[f'd{i}']=o[16+i]
        return r
