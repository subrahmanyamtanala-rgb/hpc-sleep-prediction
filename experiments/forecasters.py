"""Accuracy of alternative forecasters, with and without system-state and user features; saves the best richer forecast"""
import sys,json; sys.path[:0]=['src']; from forecast import *; from sklearn.ensemble import HistGradientBoostingRegressor as GB; from sklearn.linear_model import Ridge; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
torch.set_num_threads(1); HH=[1,3,11]; out={}
def rich(tr,Y):
    """running and queued cores in the original log, expected ends, recent completions, active users, same time yesterday and last week"""
    d,procs=load(tr); nb=len(Y); t=np.arange(nb)*CTRL; st=d['st']; en=st+d['run']; p=d['p']/procs
    def level(a,b,w=p): x=np.bincount(np.clip(np.ceil(a/CTRL),0,nb).astype(int),w,nb+1)-np.bincount(np.clip(np.ceil(np.maximum(b,a)/CTRL),0,nb).astype(int),w,nb+1); return np.cumsum(x)[:nb]
    run=level(st,en); que=level(d['sub'],st); nq=level(d['sub'],st,np.ones(len(p))); rq=st+d['req']; soon=[level(np.maximum(st,rq-m),np.minimum(en,rq)) for m in(10,60)]   # requested end is near
    ended=[level(en,en+m) for m in(10,30,60)]; nend=level(en,en+30,np.ones(len(p))); D=1440//CTRL; past=lambda k,h:np.r_[np.zeros((k)),Y[:-k,h]]
    ub=(d['sub']//CTRL).astype(int); us=np.zeros(nb); last={}; dq=[]
    import collections; act=collections.Counter(); q=collections.deque(); k=0
    for i in range(nb):
        while k<len(ub) and ub[k]<i: act[d['user'][k]]+=1; q.append((ub[k],d['user'][k])); k+=1
        while q and q[0][0]<i-12:
            _,u=q.popleft(); act[u]-=1
            if act[u]==0: del act[u]
        us[i]=len(act)
    return np.stack([run,que,np.log1p(nq)]+soon+ended+[np.log1p(nend),us/10]+[past(D,h) for h in HH]+[past(7*D,h) for h in HH],1).astype(np.float32)
for tr in LOGS:
    X,Y,_,procs=build(tr); itr,iv,ite=widx(TRAIN[tr]),widx(FVAL[tr]),widx(TEST[tr]); z=np.load(f'data/fc_{tr}.npz'); P=z['P']/procs; sig=z['sig']/procs; T=Y[ite]; mean=Y[itr].mean(0); d={}
    r=lambda A:(100*np.sqrt(((A-T[:,HH])**2).mean(0))).round(2).tolist(); d['mean']=r(mean[HH]); d['lstm']=r(P[ite][:,HH])
    d['mae_mean']=(100*np.abs(mean-T).mean(0)[HH]).round(2).tolist(); d['mae_lstm']=(100*np.abs(P[ite]-T).mean(0)[HH]).round(2).tolist(); d['zero']=[round(float((T[:,h]==0).mean()),3) for h in HH]; d['burst']=[]
    for h in HH: m=T[:,h]>=np.quantile(T[:,h],.9); d['burst'].append([round(float(100*T[m,h].mean()),1),round(float(100*P[ite][m,h].mean()),1)])
    d['cover']=(100*(T<=P[ite]+sig).mean(0)[HH]).round(1).tolist()
    base=lambda i:np.concatenate([X[i-1],X[i-2],X[i-3]]+[np.stack([X[i-1-k,:3] for k in range(a,b)]).mean(0) for a,b in((0,6),(6,12),(12,24),(24,36))],1); Z=rich(tr,Y); full=lambda i:np.concatenate([base(i),Z[i]],1)
    def sel(ms,F):
        A,B,C=F(itr),F(iv),F(ite); o=[]
        for h in HH: g=min((m().fit(A,Y[itr,h]) for m in ms),key=lambda g:((g.predict(B)-Y[iv,h])**2).mean()); o.append(np.maximum(g.predict(C),0))
        return np.stack(o,1)
    rd=[lambda l=l:make_pipeline(StandardScaler(),Ridge(l)) for l in(1,100,1e4)]; gb=[lambda n=n:GB(learning_rate=.03,max_iter=n,max_leaf_nodes=15,min_samples_leaf=100,random_state=0) for n in(30,100,200)]
    d['ridge']=r(sel(rd,base)); d['trees']=r(sel(gb,base)); d['ridge_rich']=r(sel(rd,full)); d['trees_rich']=r(sel(gb,full))
    torch.manual_seed(0); d['lstm_big']=r(predict(fit(X,Y,itr,iv,Net(128,2),1e-3,12,3),X)[ite][:,HH]); out[tr]=d; print(tr,d,flush=True); json.dump(out,open('results/forecasters.json','w'),indent=1)
