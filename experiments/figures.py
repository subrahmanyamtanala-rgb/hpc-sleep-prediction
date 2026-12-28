"""Figures of the paper from the result files. Writes PDFs to figures/."""
import sys; sys.path.insert(0,'experiments'); import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from analyse import *
plt.rcParams.update({'font.size':9,'axes.labelsize':9,'axes.titlesize':9,'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,'axes.titlelocation':'left','legend.frameon':False,'savefig.bbox':'tight','pdf.fonttype':42,'font.family':'DejaVu Sans'})
NM={'BLUE':'BLUE','HPC2N':'HPC2N','SP2':'SDSC SP2','PIK':'PIK','ANL':'ANL Intrepid','CTC':'CTC SP2'}; FIG={}
ST=dict(always=('Always-on','X','#000000'),timeout=('Timeout','D','#6B6B6B'),pabfd=('PABFD placement','v','#9A5BA5'),reactive=('Reactive','o','#0072B2'),mpc=('MPC, LSTM forecast','s','#D55E00'),mpc_perfect=('MPC, perfect information','^','#00805A'))
def save(f,n): f.savefig(f'figures/{n}.pdf'); FIG[n]=f
def ratio():
    f,A=plt.subplots(1,2,figsize=(7.0,3.0),sharey=True); MK={3:('o','#56A0D3'),10:('s','#0B5394'),20:('^','#7A3E00')}
    for ax,a,t in zip(A,('mpc_perfect','mpc'),('Perfect information','LSTM forecast')):
        for W in WS:
            for G in GS:
                r=ci(tuned(a,W,G).J-tuned('reactive',W,G).J,'',False); x=W/G*{3:.96,10:1,20:1.04}[W]; m,c=MK[W]
                ax.plot([x]*5,[r[k] for k in F],m,mfc='none',mec=c,ms=3,alpha=.6,mew=.6); ax.errorbar(x,r['diff'],[[r['diff']-r['lo']],[r['hi']-r['diff']]],fmt=m,c=c,ms=6,capsize=2,lw=1.1,label=f'Wake-up {W} min' if G==5 else None)
        ax.axhline(0,c='k',lw=.7); ax.axvline(1,c='#6B6B6B',lw=.7,ls=':'); ax.set_xscale('log'); ax.set_xticks([.1,.2,.5,1,2,4]); ax.set_xticklabels(['0.1','0.2','0.5','1','2','4']); ax.minorticks_off(); ax.set_title(t); ax.set_xlabel('Wake-up time / grace period'); ax.grid(alpha=.25)
    A[0].set_ylabel('Score difference to reactive rule\n(points, lower is better)'); f.subplots_adjust(bottom=.27,wspace=.06); f.legend(*A[0].get_legend_handles_labels(),ncol=3,loc='lower center',bbox_to_anchor=(.5,-.02)); save(f,'fig_ratio')
def pareto():
    f,A=plt.subplots(1,3,figsize=(7.0,2.7),sharey=True); d=T[T.trace.isin(F)]
    for ax,W in zip(A,WS):
        for l,ls in(('reactive','-'),('mpc','--'),('mpc_perfect',':')):
            q=d[(d.label==l)&(d.wake==W)]; q=q[(l=='reactive')|q.par.str.endswith(' 3]')]; g=q.groupby('par')[['erel','L10']].mean(); g=g.loc[sorted(g.index,key=lambda s:float(s.strip('[').split(',')[0]))]; n,m,c=ST[l]; ax.plot(g.L10,g.erel,ls,marker=m,c=c,ms=4,lw=1.1,label=n)
        ax.set_title(f'Wake-up {W} min'); ax.set_xlabel('Late jobs (%)'); ax.grid(alpha=.25); ax.margins(.06)
    A[0].set_ylabel('Energy (% of always-on)'); f.subplots_adjust(bottom=.3,wspace=.08); f.legend(*A[0].get_legend_handles_labels(),ncol=3,loc='lower center',bbox_to_anchor=(.5,-.02)); save(f,'fig_pareto')
def learning():
    f,A=plt.subplots(1,5,figsize=(7.2,2.4))
    for ax,t in zip(A,F):
        for m,c,n,ls in(('sac','#3A8FC0','SAC','-'),('sacmpc','#B07A00','SAC-MPC','--')):
            q=np.array([json.load(open(f'results/log_{m}_{t}_{s}.json')) for s in range(3)]); x=q[0,:,0]/1e3
            for y in q[:,:,1]: ax.plot(x,y-q[0,0,1],ls,c=c,lw=.5,alpha=.55)
            ax.plot(x,q[:,:,1].mean(0)-q[0,0,1],ls,c=c,lw=1.6,label=n)
        ax.axhline(0,c='k',lw=.8); ax.set_title(NM[t]); ax.set_xticks([0,30,60]); ax.margins(x=.05); ax.set_ylim(-3,12); ax.grid(alpha=.2)
        if t!=F[0]: ax.set_yticklabels([])
    A[0].set_ylabel('Score change from\ntuned start (points)'); A[2].set_xlabel('Training steps (thousands)'); f.subplots_adjust(bottom=.34,wspace=.12); f.legend(*A[0].get_legend_handles_labels(),ncol=2,loc='lower center',bbox_to_anchor=(.5,-.02)); save(f,'fig_learning')
def estimator():
    q=pd.read_csv('results/thermal.csv').set_index('label'); f,A=plt.subplots(1,2,figsize=(6.6,2.7)); fl=lambda x:np.maximum(x,.05)
    for ax,v,n in zip(A,('e','L'),('Energy (% of always-on)','Late jobs (%)')):
        g=q.loc[[f'fixed{k}' for k in(0,5,10,15,20)]]; ax.plot(fl(g.tviol),g[v],'-D',c='#6B6B6B',ms=4,lw=1,label='Fixed margin 0 to 20%'); 
        for k in(0,10,20): ax.annotate(f'{k}%',(fl(g.tviol[f'fixed{k}']),g[v][f'fixed{k}']),xytext=(5,4),textcoords='offset points',fontsize=8)
        g=q.loc[['base','buf05','buf1']]; ax.plot(fl(g.tviol),g[v],'--o',c='#0072B2',ms=5,lw=1,label='Estimator, buffer 0, 0.5, 1 K'); ax.set_xscale('log'); ax.set_xlabel('Host-minutes above limit per week'); ax.set_ylabel(n); ax.grid(alpha=.25); ax.margins(.1)
        for k,b in(('0','base'),('0.5','buf05'),('1 K','buf1')): ax.annotate(k,(fl(q.tviol[b]),q[v][b]),xytext=(3,6),textcoords='offset points',fontsize=8,color='#005A8D')
    f.subplots_adjust(bottom=.32,wspace=.3); f.legend(*A[0].get_legend_handles_labels(),ncol=2,loc='lower center',bbox_to_anchor=(.5,-.02)); save(f,'fig_estimator')
if __name__=='__main__':
    for g in(ratio,pareto,learning,estimator): g(); plt.close('all')
