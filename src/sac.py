"""Compact soft actor-critic. Actions are corrections around the tuned reactive reserve (sac) or MPC settings (sacmpc)."""
import torch,torch.nn as nn,numpy as np,sys,copy,json,os
from run import *
torch.set_num_threads(1); A=2; W=10; G=10
def mlp(i,o): return nn.Sequential(nn.Linear(i,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,o))
class Actor(nn.Module):
    def __init__(s,n=14): super().__init__(); s.f=mlp(n,2*A)
    def forward(s,x,det=False):
        m,l=s.f(x).chunk(2,-1); l=l.clamp(-5,1)
        if det: return torch.tanh(m),None
        d=torch.distributions.Normal(m,l.exp()); u=d.rsample(); a=torch.tanh(u); return a,(d.log_prob(u)-torch.log(1-a**2+1e-6)).sum(-1,keepdim=True)
class Env:
    def __init__(e,tr,w,method,base,seed=0):
        s=e.s=Sim(tr,w,wake=W,seed=seed,grace=G); e.F=arr(s,'lstm'); e.m=method; e.b=base; e.o=np.zeros(14,np.float32); e.i=0; e.d=np.zeros(2)
        if method=='sacmpc': sg=np.ascontiguousarray(fc(tr)['sig'],np.float64); lib.mpc_init(s.h,ptr(sg))
        e.jm=len(s.sub)/(s.T/CTRL); e.eb=(s.idle.sum()+.5*s.dPm.sum())*CTRL/6e4
    def fp(e): return e.F.ctypes.data+min(e.i,len(e.F)-1)*K*8
    def obs(e): lib.obs(e.s.h,e.fp(),ptr(e.o)); return e.o.copy()
    def step(e,a):
        h=e.s.h
        if e.m=='sac': lib.demand(h,ptr(e.d[:1]),ptr(e.d[1:])); t=e.d.sum()+max(0,e.b+.2*a[0])*lib.capsum(h)
        else: t=lib.mpc(h,max(0,e.b[0]+1.5*a[0]),e.b[1]*10**float(a[1]),e.fp(),0)
        lib.apply_capacity(h,float(t)); lib.advance(h); e.i+=1; return -(lib.get(h,1)/e.eb+2*lib.get(h,2)/e.jm), e.i>=e.s.T//CTRL
def evaluate(pi,tr,w,method,base):
    e=Env(tr,w,method,base); done=False; L=[(m.weight.detach().numpy(),m.bias.detach().numpy()) for m in pi.f if isinstance(m,nn.Linear)]
    while not done:
        x=e.obs()
        for i,(M,b) in enumerate(L): x=M@x+b; x=np.maximum(x,0) if i<2 else x
        done=e.step(np.tanh(x[:A]))[1]
    return e.s.metrics()
def train(method,tr,seed,steps=69120,gam=.98,ck=30):
    torch.manual_seed(seed); rng=np.random.default_rng(seed); pi=Actor(); Q=nn.ModuleList([mlp(14+A,1),mlp(14+A,1)]); QT=copy.deepcopy(Q)
    op=torch.optim.Adam(pi.parameters(),5e-4); oq=torch.optim.Adam(Q.parameters(),1e-3); la=torch.tensor(np.log(.1),requires_grad=True,dtype=torch.float32); oa=torch.optim.Adam([la],5e-4)
    B=np.zeros((steps,14*2+A+1),np.float32); n=0; best=1e9; log=[]; base=json.load(open('results/best.json'))[f"{W}|{G}|{tr}|{'reactive' if method=='sac' else 'mpc'}"]
    nn.init.uniform_(pi.f[-1].weight,-1e-2,1e-2); nn.init.zeros_(pi.f[-1].bias); V=TUNE[tr][::2]; er={w:episode(tr,w,'always',wake=W)['energy'] for w in V}
    J=lambda:np.mean([100*(m:=evaluate(pi,tr,w,method,base))['energy']/er[w]+2*m[f'L{G}'] for w in V]); log.append([0,float(J())])
    while n<steps:
        e=Env(tr,int(rng.choice(TRAIN[tr])),method,base,int(rng.integers(1000))); o=e.obs(); done=False
        while not done and n<steps:
            a=rng.uniform(-1,1,A) if n<2000 else pi(torch.tensor(o)[None])[0][0].detach().numpy(); r,done=e.step(a); o2=e.obs(); B[n]=np.concatenate([o,a,[r],o2]); n+=1; o=o2
            if n>=2000 and n%2==0:
                b=torch.tensor(B[rng.integers(0,n,256)]); x,ac,rr,x2=b[:,:14],b[:,14:14+A],b[:,14+A:15+A],b[:,15+A:]; al=la.exp().detach()
                with torch.no_grad(): a2,lp=pi(x2); z=torch.cat([x2,a2],1); y=.1*rr+gam*(torch.min(QT[0](z),QT[1](z))-.1*al*lp)
                z=torch.cat([x,ac],1); L=sum(((q(z)-y)**2).mean() for q in Q); oq.zero_grad(); L.backward(); oq.step()
                an,lp=pi(x); z=torch.cat([x,an],1); L=(.1*al*lp-torch.min(Q[0](z),Q[1](z))).mean(); op.zero_grad(); L.backward(); op.step()
                L=-(la*(lp.detach()-A)).mean(); oa.zero_grad(); L.backward(); oa.step()
                with torch.no_grad():
                    for p,q in zip(Q.parameters(),QT.parameters()): q.lerp_(p,.005)
            if n%(steps//ck)==0:
                j=float(J()); log.append([n,j])
                if j<best: best=j; torch.save(pi.state_dict(),f'results/pi_{method}_{tr}_{seed}.pt')
    json.dump(log,open(f'results/log_{method}_{tr}_{seed}.json','w')); print(method,tr,seed,'start',round(log[0][1],2),'best',round(best,2),flush=True)
if __name__=='__main__': train(sys.argv[1],sys.argv[2],int(sys.argv[3]))
