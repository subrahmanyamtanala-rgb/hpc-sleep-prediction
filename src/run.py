import numpy as np, os
from sim import *
FC={}; METH={'always':0,'timeout':1,'reactive':2,'fcrule':3,'mpc':4}
def fc(tr):
    if tr not in FC: FC[tr]=dict(np.load(os.path.join(DATA,f'fc_{tr}.npz')))
    return FC[tr]
def arr(s,mode):
    """future arrivals in cores: P = LSTM forecast, R = true arrivals counted for their requested time, Y = true arrivals and runtimes"""
    n=s.T//CTRL
    if mode=='none': return np.zeros((n,K))
    i=s.t0//CTRL; return np.ascontiguousarray(fc(s.tr)[{'lstm':'P','arrivals':'R','perfect':'Y'}[mode]][i:i+n],np.float64)
def episode(tr,wk,method,par=None,info='lstm',G=(5,10,20,30),**kw):
    s=Sim(tr,wk,**kw); F=arr(s,info) if method in('mpc','fcrule') else np.zeros((1,K)); a,b=par if method=='mpc' else (par or 0.,0.)
    if method=='mpc': sg=np.ascontiguousarray(fc(tr)['sig'],np.float64); lib.mpc_init(s.h,ptr(sg))
    lib.episode(s.h,METH[method],float(a),float(b),ptr(F),int(info=='perfect')); return s.metrics(G)
