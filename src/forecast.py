"""LSTM forecast of cores held at t+h by jobs that arrive within (t,t+h]; also stores the true values."""
import numpy as np, torch, json, os, sys
from sim import *
H=36
def build(tr):
    d,procs=load(tr); nb=int(d['sub'][-1]//CTRL)+2; b=(d['sub']//CTRL).astype(int)
    arr=np.bincount(b,d['p'],nb); cnt=np.bincount(b,minlength=nb).astype(float); work=np.bincount(b,d['p']*np.minimum(d['req'],600)/60,nb)
    def target(rt):
        Y=np.zeros((nb,K),np.float32)
        for h in range(1,K+1):
            for back in range(h): al=np.bincount(b,d['p']*(d['sub']+rt>=(b-back+h)*CTRL),nb); Y[:nb-back,h-1]+=al[back:]
        return Y/procs
    t=np.arange(nb)*CTRL/1440; X=np.stack([np.log1p(arr)/5,np.log1p(cnt)/3,np.log1p(work)/6,np.sin(2*np.pi*t),np.cos(2*np.pi*t),np.sin(2*np.pi*t/7),np.cos(2*np.pi*t/7)],1).astype(np.float32)
    return X,target(d['run']),target(d['req']),procs
class Net(torch.nn.Module):
    def __init__(s,n=48,l=1): super().__init__(); s.l=torch.nn.LSTM(7,n,l,batch_first=True,dropout=.1 if l>1 else 0.); s.o=torch.nn.Linear(n,K)
    def forward(s,x): return s.o(s.l(x)[0][:,-1])
def widx(w): B=WEEK//CTRL; return np.concatenate([np.arange(x*B,(x+1)*B) for x in w])
def windows(X,i): return torch.tensor(np.stack([X[j-H:j] for j in i]))
def fit(X,Y,itr,iv,net,lr,epochs=25,pat=5):
    op=torch.optim.Adam(net.parameters(),lr); Xt,Yt=windows(X,itr),torch.tensor(Y[itr]); Xv,Yv=windows(X,iv),torch.tensor(Y[iv]); best=9e9; bad=0
    for ep in range(epochs):
        net.train()
        for ix in torch.randperm(len(itr)).split(256): l=((net(Xt[ix])-Yt[ix])**2).mean(); op.zero_grad(); l.backward(); op.step()
        net.eval()
        with torch.no_grad(): v=((net(Xv)-Yv)**2).mean().item()
        if v<best: best=v; sd={k:x.clone() for k,x in net.state_dict().items()}; bad=0
        else:
            bad+=1
            if bad>pat: break
    net.load_state_dict(sd); net.eval(); return net
def predict(net,X):
    with torch.no_grad(): return np.maximum(np.vstack([np.zeros((H,K)),np.concatenate([net(windows(X,i)).numpy() for i in np.array_split(np.arange(H,len(X)),200)])]),0)
if __name__=='__main__':
    torch.set_num_threads(1)
    for tr in sys.argv[1:]:
        torch.manual_seed(0); X,Y,R,procs=build(tr); itr=widx(TRAIN[tr]); P=predict(fit(X,Y,itr,widx(FVAL[tr]),Net(),2e-3),X)
        np.savez(os.path.join(DATA,f'fc_{tr}.npz'),P=P*procs,Y=Y*procs,R=R*procs,sig=(P-Y)[itr].std(0)*procs); print(tr,'done',flush=True)
