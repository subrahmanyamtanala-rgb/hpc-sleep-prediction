"""Prints the LaTeX tables of the paper from the result files: python experiments/tables.py"""
from analyse import *
NM={'BLUE':'BLUE','HPC2N':'HPC2N','SP2':'SDSC SP2','PIK':'PIK','ANL':'ANL Intrepid','CTC':'CTC SP2'}
sg=lambda x,d=1:('$-$' if round(x,d)<0 else '')+f'{abs(round(x,d)):.{d}f}'
iv=lambda r,d=1:f"{sg(r['diff'],d)} [{sg(r['lo'],d)}, {sg(r['hi'],d)}]"
def dif(a,b,W,G,m='J'): return ci(tuned(a,W,G)[m]-tuned(b,W,G)[m],'',False)
def logs():
    import sys; sys.path.insert(0,'src'); from sim import LOGS
    a=T[T.label=='always'].groupby('trace')[['jobs','util','hosts','L10']].agg(dict(jobs='sum',util='mean',hosts='first',L10='mean')); yr=dict(BLUE='2000--2003',HPC2N='2002--2006',SP2='1998--2000',PIK='2009--2012',ANL='2009',CTC='1996--1997'); rg=lambda w:f'{w[0]}--{w[-1]}'
    s=r'''\begin{table}[t]\caption{Workload logs. Weeks are counted from the start of each log. Load is the work submitted in the test weeks as a share of installed cores. The last column is the share of late jobs of the always-on cluster at $G=10$\,min.}\label{tab:logs}\centering\footnotesize\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{@{}llrrlllrrr@{}}\toprule
& & Machine & Simulated & \multicolumn{3}{c}{Weeks} & Test & Load & Late\\\cmidrule(lr){5-7}
Log & Years & cores & hosts & Forecaster & Tuning & Test & jobs & (\%) & (\%)\\\midrule
'''
    for t in F+['CTC']:
        L=LOGS[t]; q=a.loc[t]
        if t=='CTC': s+='\\addlinespace\n'
        s+=f"{NM[t]}{' (apart)' if t=='CTC' else ''} & {yr[t]} & {L[1]*L[2]:,} & {int(q.hosts)} & {rg(L[3])} & {rg(L[5])} & {rg(L[6])} & {int(q.jobs):,} & {q.util:.0f} & {q.L10:.1f}\\\\\n"
    return s+'\\bottomrule\\end{tabular}\\end{table}', int(a.loc[F].jobs.sum())
ML=[('timeout','Timeout'),('breakeven','Break-even timeout'),('pabfd','PABFD placement'),('reactive','Reactive'),('fcrule','Forecast rule, LSTM'),('mpc_none','MPC, no forecast'),('mpc','MPC, LSTM'),('fcrule_arr','Forecast rule, true arrivals'),('mpc_arr','MPC, true arrivals'),('mpc_perfect','MPC, perfect information')]
def main():
    m=lambda l,W,c:tuned(l,W,10).loc[F][c].groupby('trace').mean().mean(); a=tuned('always',10,10).loc[F]
    s=r'''\begin{table}[t]\caption{Mean results over the 60 test weeks at $G=10$\,min. Energy is relative to the always-on cluster (\%), which has @A@\% late jobs and $\mathcal J=@B@$. Lower $\mathcal J$ is better.}\label{tab:main}\centering\footnotesize\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{@{}lrrrrrrrrr@{}}\toprule
& \multicolumn{3}{c}{Wake-up 3 min} & \multicolumn{3}{c}{10 min} & \multicolumn{3}{c}{20 min}\\\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}
Method & Energy & Late & $\mathcal J$ & Energy & Late & $\mathcal J$ & Energy & Late & $\mathcal J$\\\midrule
'''.replace('@A@',f"{a.L.groupby('trace').mean().mean():.1f}").replace('@B@',f"{a.J.groupby('trace').mean().mean():.1f}")
    for i,(l,n) in enumerate(ML):
        if i in(3,7): s+='\\addlinespace\n'
        s+=n+''.join(f" & {m(l,W,'erel'):.1f} & {m(l,W,'L'):.1f} & {m(l,W,'J'):.1f}" for W in WS)+'\\\\\n'
    return s+'\\bottomrule\\end{tabular}\\end{table}'
def pairs():
    s=r'''\begin{table}[t]\caption{Paired differences over the 60 test weeks at $G=10$\,min: mean of the five log means [95\% $t$ interval]. Negative values favour the first method. The last column counts logs in which the first method has the lower $\mathcal J$.}\label{tab:stats}\centering\footnotesize\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}lrlllr@{}}\toprule
Comparison & $W$ & Energy (points) & Late jobs (points) & $\mathcal J$ (points) & Logs\\\midrule
'''
    for k,(a,b,n) in enumerate((('reactive','always','Reactive vs always-on'),('reactive','timeout','Reactive vs timeout'),('mpc','reactive','MPC, LSTM vs reactive'),('mpc','mpc_none','MPC, LSTM vs no forecast'),('mpc_perfect','reactive','MPC, perfect vs reactive'),('mpc_arr','mpc_perfect','MPC, true arrivals vs perfect'),('fcrule_arr','reactive','Forecast rule, true arr. vs reactive'))):
        if k: s+='\\addlinespace\n'
        for W in WS: r=[dif(a,b,W,10,m) for m in('erel','L','J')]; s+=f"{n if W==3 else ''} & {W} & "+' & '.join(iv(x) for x in r)+f" & {r[2]['neg']}/5\\\\\n"
    return s+'\\bottomrule\\end{tabular}\\end{table}'
def ratio():
    s=r'''\begin{table}[t]\caption{Difference from the reactive rule in $\mathcal J$ for each wake-up time and grace period: mean [95\% $t$ interval] and number of logs in which the MPC is better. Both controllers are tuned for each case. Cells with $W\ge G$ are in bold.}\label{tab:ratio}\centering\footnotesize\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrllll@{}}\toprule
Information & $W$ & $G=5$\,min & $G=10$\,min & $G=20$\,min & $G=30$\,min\\\midrule
'''
    for a,n in(('mpc_perfect','Perfect'),('mpc','LSTM forecast')):
        if a=='mpc': s+='\\addlinespace\n'
        for W in WS:
            c=[]
            for G in GS: r=dif(a,'reactive',W,G); x=f"{iv(r)} {r['neg']}/5"; c.append(('\\textbf{'+sg(r['diff'])+'}'+x[len(sg(r['diff'])):]) if W>=G else x)
            s+=f"{n if W==3 else ''} & {W} & "+' & '.join(c)+'\\\\\n'
    return s+'\\bottomrule\\end{tabular}\\end{table}'
def perlog():
    L=[('always','Always-on'),('timeout','Timeout'),('reactive','Reactive'),('mpc','MPC, LSTM'),('mpc_perfect','MPC, perfect information')]; Q=F+['CTC']
    s=r'''\begin{table}[t]\caption{Results per log at $W=G=10$\,min: mean weekly energy (kWh) and late jobs (\%). CTC SP2 is not part of the pooled results.}\label{tab:log}\centering\footnotesize\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}l'''+'rr'*6+r'''@{}}\toprule
'''+''.join(f'& \\multicolumn{{2}}{{c}}{{{NM[q]}}}' for q in Q)+'\\\\'+''.join(f'\\cmidrule(lr){{{2+2*i}-{3+2*i}}}' for i in range(6))+'\nMethod'+' & kWh & Late'*6+'\\\\\\midrule\n'
    for l,n in L:
        d=tuned(l,10,10).groupby('trace')[['energy','L']].mean(); s+=n+''.join(f' & {d.energy[q]:,.0f} & {d.L[q]:.1f}' for q in Q)+'\\\\\n'
    return s+'\\bottomrule\\end{tabular}\\end{table}'
def fcst():
    f=json.load(open('results/forecasters.json')); s=r'''\begin{table}[t]\caption{Root-mean-square error of forecasts of cores held by jobs yet to arrive, test weeks, as a percentage of the machine size. ``Rich'' adds system-state and user inputs. The last two columns give the mean actual value and the mean LSTM forecast in the 10\% of steps with the highest actual value, 10 minutes ahead.}\label{tab:fc}\centering\footnotesize\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrrrrrrrrrrrr@{}}\toprule
& \multicolumn{7}{c}{10 minutes ahead} & \multicolumn{3}{c}{60 minutes ahead} & \multicolumn{2}{c}{Bursts}\\\cmidrule(lr){2-8}\cmidrule(lr){9-11}\cmidrule(lr){12-13}
Log & Mean & LSTM & Large & Ridge & Trees & Ridge, & Trees, & Mean & LSTM & Trees, & Actual & LSTM\\
& & & LSTM & & & rich & rich & & & rich & & \\\midrule
'''
    for t in F+['CTC']:
        q=f[t]; s+=NM[t]+''.join(f' & {q[k][0]:.1f}' for k in('mean','lstm','lstm_big','ridge','trees','ridge_rich','trees_rich'))+''.join(f' & {q[k][2]:.1f}' for k in('mean','lstm','trees_rich'))+f" & {q['burst'][0][0]:.0f} & {q['burst'][0][1]:.0f}\\\\\n"
    return s+'\\bottomrule\\end{tabular}\\end{table}'
if __name__=='__main__':
    print(logs()[0]); [print(f(),end='\n\n') for f in(main,pairs,ratio,perlog,fcst)]
