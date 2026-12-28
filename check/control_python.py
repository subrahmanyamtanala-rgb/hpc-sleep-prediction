import numpy as np, highspy, time
from sim import *
K=12
def fc_alive(s,true=False,d=0):
    """cores of running + queued jobs predicted to be needed at steps 1..K; queued jobs can start only after a boot (d steps)"""
    h=np.arange(1,K+1)*CTRL; out=np.zeros(K); L=s.run if true else s.est
    for j in s.jobs:
        r=(s.end[j]-s.t) if true else s.start[j]+L[j]-s.t; r=r if r>0 else max(15.,.5*(s.t-s.start[j])); out+=s.p[j]*(r>h)
    for j in s.q: out+=s.p[j]*(max(L[j],1)+d*CTRL>h)
    return out
class MPC:
    """Economic MPC (LP): awake hosts per type over K steps, newsvendor reserve rho*sigma, shortfall penalty lb"""
    def __init__(m,s,sigma):
        m.sig=sigma; m.T=[]; m.cb=None; n3=3*K; h=m.h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1)
        inf=highspy.kHighsInf; m.idle=np.array([v[1][0] for v in SPEC.values()]); m.pk=np.array([v[1][-1] for v in SPEC.values()])
        dt=CTRL/60.
        # vars: n[c,k], on[c,k], b[k]
        for c in range(3):
            for k in range(K): h.addVar(0,float(s.ntype[c])); h.changeColCost(h.getNumCol()-1,(m.idle[c]-PSLEEP)*dt)
        for c in range(3):
            for k in range(K): h.addVar(0,inf); h.changeColCost(h.getNumCol()-1,(.5*(m.pk[c]+m.idle[c])-m.idle[c])*s.W/60)
        for k in range(K): h.addVar(0,inf)
        N=lambda c,k:c*K+k; O=lambda c,k:n3+c*K+k; m.B=lambda k:2*n3+k
        m.d=int(np.ceil(s.W/CTRL)); m.sw=[]; m.cr=[]; m.cap=[]
        for c in range(3):
            for k in range(K):   # powered hosts: n_k - n_{k-1} - on_k <= 0
                if k: h.addRow(-inf,0,3,np.array([N(c,k),N(c,k-1),O(c,k)],dtype=np.int32),np.array([1.,-1.,-1.]))
                else: h.addRow(-inf,0,2,np.array([N(c,0),O(c,0)],dtype=np.int32),np.array([1.,-1.])); m.sw.append(h.getNumRow()-1)
        for k in range(K):       # usable cores (hosts switched on during the last d steps excluded) + shortfall >= demand
            ix=[N(c,k) for c in range(3)]; v=[1.]*3
            for c in range(3):
                for j in range(max(0,k-m.d+1),k+1): ix.append(O(c,j)); v.append(-1.)
            m.cap.append([(i,x,(i%n3)//K) for i,x in zip(ix,v)]); ix.append(m.B(k)); v.append(1.)
            h.addRow(0,inf,len(ix),np.array(ix,dtype=np.int32),np.array(v)); m.cr.append(h.getNumRow()-1)
        m.N=N; m.O=O
    def __call__(m,s,rho,lb,arr,true=False):
        t=time.perf_counter(); h=m.h; inf=highspy.kHighsInf
        D=fc_alive(s,true,m.d)+arr+rho*m.sig; run,q=s.demand(); D=np.concatenate([[run+q],D[:-1]])   # step 0 = demand now
        D[0]+=rho*m.sig[0]; D=np.minimum(D,s.cap.sum())
        wk=s.state==2; D=np.array([D[k]+s.cap[wk&(s.wake>s.t+k*CTRL)].sum() for k in range(K)])  # still booting
        cb=np.array([s.cap[s.type==c].mean() for c in range(3)])
        for c in range(3):
            h.changeRowBounds(m.sw[c],-inf,float(((s.state>0)&(s.type==c)).sum()))
            pass
        if m.cb is None or np.abs(cb-m.cb).max()>.02:
            m.cb=cb
            for k in range(K):
                for i,x,c in m.cap[k]: h.changeCoeff(m.cr[k],i,x*float(cb[c]))
        cb=m.cb
        for k in range(K):
            h.changeRowBounds(m.cr[k],float(max(D[k],0)),inf); h.changeColCost(m.B(k),float(lb))
        h.run(); x=np.array(h.getSolution().col_value); m.T.append(time.perf_counter()-t)
        a=np.array([x[m.N(c,0)] for c in range(3)])@cb
        return max(a,run+q)       # never below current demand, so the reactive rule without reserve is nested
