/* Minute-resolution simulator of a virtualised HPC cluster, with the economic MPC solved by HiGHS. */
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "highs/interfaces/highs_c_api.h"
#define KH 12
#define CTRL 5
#define PSLEEP 6.0
#define TMAX 41.0
#define TMIG (1.3*4.0/1.25/60)
#define EMIG (TMIG*60*2*14/3.6e6)
#define NL 13
typedef struct { int n,cap; int *h,*a; } Alloc;
typedef struct {
  int N,n,T,WARM,W,slpt,order,thermal,ope,cons,rk,ntype[3]; double lim,thr,kappa,marg,nm,t0,rate;
  int *type,*cores; double *idle,*pmax,*dP,*dPt,*R,*Rt,*tau,*off,*phase,*g0; double ga; double *noise;
  double *sub,*run,*runh,*req,*allow; int *p,*user; double *h1,*h2; /* last two runtimes per user, <0 if none */
  int t,nxt; int *used,*state,*cap,*f,*ord; double *wk,*temp,*th,*J,*pu,*idles,*g; double *start,*end,*est; char *viol; Alloc *al;
  int nr,*rj,nq,*q; /* running jobs in start order, queue */
  double E,stepE,tpeak,therr,nomerr; int nherr,stepV; long nmig,nwake,tviol,hm,awk; int *vrun; char *vh; long vev; int vmax; double *slp; int *ld;
  double rs[4][2],rn[4][2],js,jn; int *tmp; double *key; int *sc;
  void *H; int *nzr,*nzc,*nzt,nnz,capr0; double *nzv,cb[3]; int cbset,d; double sig[KH],lpidle[3],lppk[3]; int nlp;
} Sim;
#define NEW(x,n) x=calloc((n)>0?(n):1,sizeof(*(x)))
static double dmax(double a,double b){return a>b?a:b;} static double dmin(double a,double b){return a<b?a:b;}
static void freev(Sim*s,int*f){for(int i=0;i<s->N;i++){int c=s->cap[i]-s->used[i];f[i]=s->state[i]==1&&c>0?c:0;}}
static const double *KEY; static const int *KU; 
static int cmpk(const void*a,const void*b){int i=*(int*)a,j=*(int*)b; if(KEY[i]!=KEY[j])return KEY[i]<KEY[j]?-1:1; if(KU[i]!=KU[j])return KU[i]>KU[j]?-1:1; return i-j;}
static void rankh(Sim*s,int*o){int N=s->N;
  if(s->rk){for(int i=0;i<N;i++){int u=s->used[i]+1; if(u>s->cores[i])u=s->cores[i]; o[i]=i; s->key[i]=s->dP[i*NL+u]-s->dP[i*NL+u-1];} KEY=s->key;KU=s->used;qsort(o,N,sizeof(int),cmpk);return;}
  int cnt[40]={0},pos[40],b; for(int i=0;i<N;i++)cnt[s->type[i]*NL+(NL-1-s->used[i])]++; for(b=0,pos[0]=0;b<39;b++)pos[b+1]=pos[b]+cnt[b]; for(int i=0;i<N;i++)o[pos[s->type[i]*NL+(NL-1-s->used[i])]++]=i;}
static void addal(Alloc*A,int h,int a){for(int i=0;i<A->n;i++)if(A->h[i]==h){A->a[i]+=a;return;} if(A->n==A->cap){A->cap=A->cap?2*A->cap:4;A->h=realloc(A->h,A->cap*sizeof(int));A->a=realloc(A->a,A->cap*sizeof(int));} A->h[A->n]=h;A->a[A->n++]=a;}
static int getal(Alloc*A,int h){for(int i=0;i<A->n;i++)if(A->h[i]==h)return i; return -1;}
static void delal(Alloc*A,int k){A->n--;A->h[k]=A->h[A->n];A->a[k]=A->a[A->n];}
static void place(Sim*s,int j,int*f){int need=s->p[j]; rankh(s,s->ord); Alloc*A=&s->al[j];
  for(int x=0;x<s->N&&need>0;x++){int h=s->ord[x],g=f[h]; if(!g)continue; if(g>need)g=need; if(A->n==A->cap){A->cap=A->cap?2*A->cap:4;A->h=realloc(A->h,A->cap*sizeof(int));A->a=realloc(A->a,A->cap*sizeof(int));} A->h[A->n]=h;A->a[A->n++]=g; s->used[h]+=g;f[h]-=g;need-=g;}
  s->start[j]=s->t;s->end[j]=s->t+s->run[j];s->rj[s->nr++]=j;}
static Sim*QS; static int cmpq(const void*a,const void*b){int i=*(int*)a,j=*(int*)b; if(QS->p[i]!=QS->p[j])return QS->p[i]-QS->p[j]; if(QS->sub[i]!=QS->sub[j])return QS->sub[i]<QS->sub[j]?-1:1; return i-j;}
typedef struct{double e;int p;}EP; static int cmpe(const void*a,const void*b){const EP*x=a,*y=b; if(x->e!=y->e)return x->e<y->e?-1:1; return x->p-y->p;}
static EP*EB; static int EBn;
static void schedule(Sim*s){ if(!s->nq)return; int F=0,i=0,*f=s->f,*q=s->q; if(s->order==1){QS=s;qsort(q,s->nq,sizeof(int),cmpq);} freev(s,f); for(int k=0;k<s->N;k++)F+=f[k];
  while(i<s->nq&&s->p[q[i]]<=F){place(s,q[i],f);F-=s->p[q[i]];i++;} if(i){memmove(q,q+i,(s->nq-i)*sizeof(int));s->nq-=i;} if(!s->nq||F<=0)return;
  int any=0; for(int k=1;k<s->nq;k++)if(s->p[q[k]]<=F){any=1;break;} if(!any)return;
  int need=s->p[q[0]],ex=F,c=F; double sh=INFINITY; if(EBn<s->nr){EBn=2*s->nr+64;EB=realloc(EB,EBn*sizeof(EP));}
  for(int k=0;k<s->nr;k++){int j=s->rj[k];EB[k].e=dmax(s->start[j]+s->req[j],s->t+1);EB[k].p=s->p[j];} qsort(EB,s->nr,sizeof(EP),cmpe);
  for(int k=0;k<s->nr;k++){c+=EB[k].p; if(c>=need){sh=EB[k].e;ex=c-need;break;}}
  int m=1; for(int k=1;k<s->nq;k++){int j=q[k]; if(F>0&&s->p[j]<=F&&(s->t+s->req[j]<=sh||s->p[j]<=ex)){ if(s->t+s->req[j]>sh)ex-=s->p[j]; place(s,j,f);F-=s->p[j];} else q[m++]=j;} s->nq=m;}
static void bump(Sim*s,int k){double e=k*EMIG; if(s->t>=s->WARM){s->nmig+=k;s->E+=e;} s->stepE+=e;}
static void moveh(Sim*s,int i,int*f){int*o=s->tmp; rankh(s,o);
  for(int r=0;r<s->nr;r++){int j=s->rj[r];Alloc*A=&s->al[j];int x=getal(A,i); if(x<0)continue; int k=A->a[x];delal(A,x);bump(s,k);s->end[j]+=TMIG;
    for(int y=0;y<s->N&&k>0;y++){int h=o[y],g=f[h]<k?f[h]:k; if(g>0){addal(A,h,g);f[h]-=g;s->used[h]+=g;k-=g;}}} s->used[i]=0;}
static void tosleep(Sim*s,int i){if(s->slpt){s->state[i]=3;s->wk[i]=s->t+s->slpt;}else s->state[i]=0;}
static int cmpaw(const void*a,const void*b){int i=*(int*)a,j=*(int*)b; double x=(double)QS->used[i]/QS->cores[i],y=(double)QS->used[j]/QS->cores[j]; if(x!=y)return x<y?-1:1; if(QS->type[i]!=QS->type[j])return QS->type[j]-QS->type[i]; return i-j;}
static int cmpsl(const void*a,const void*b){int i=*(int*)a,j=*(int*)b; if(QS->type[i]!=QS->type[j])return QS->type[i]-QS->type[j]; if(QS->cap[i]!=QS->cap[j])return QS->cap[j]-QS->cap[i]; return i-j;}
static double oncap(Sim*s){double C=0;for(int i=0;i<s->N;i++)if(s->state[i]==1||s->state[i]==2)C+=s->cap[i];return C;}
void demand(Sim*s,double*r,double*q){*r=*q=0;for(int i=0;i<s->nr;i++)*r+=s->p[s->rj[i]];for(int i=0;i<s->nq;i++)*q+=s->p[s->q[i]];}
void apply_capacity(Sim*s,double target){double C=oncap(s);int n=0,*o=s->sc;QS=s;
  if(C<target){for(int i=0;i<s->N;i++)if(s->state[i]==0&&s->cap[i]>0)o[n++]=i; qsort(o,n,sizeof(int),cmpsl); for(int k=0;k<n&&C<target;k++){int i=o[k];s->state[i]=2;s->wk[i]=s->t+s->W;C+=s->cap[i];s->nwake+=s->t>=s->WARM;} return;}
  for(int i=0;i<s->N;i++)if(s->state[i]==1)o[n++]=i; qsort(o,n,sizeof(int),cmpaw); int*f=s->f;freev(s,f);long F=0;for(int i=0;i<s->N;i++)F+=f[i];
  for(int k=0;k<n;k++){int i=o[k]; if(C-s->cap[i]<target)continue; if(s->used[i]>0){if(!s->cons)continue; int fi=f[i]; if(F-fi<s->used[i])continue; f[i]=0;F-=fi;F-=s->used[i];moveh(s,i,f);} F-=f[i];f[i]=0;tosleep(s,i);C-=s->cap[i];}}
void timeout(Sim*s,double tau){double r,q;demand(s,&r,&q);double need=r+q,C=oncap(s); if(C<need){apply_capacity(s,need);return;} for(int i=0;i<s->N;i++)if(s->state[i]==1&&!s->used[i]&&s->idles[i]>=tau&&C-s->cap[i]>=need){tosleep(s,i);C-=s->cap[i];}}
static double gainf(Sim*s,int i){return s->g0[i]+s->ga*sin(2*M_PI*(s->t+s->t0)*s->rate/2880+s->phase[i]);}
void set_caps(Sim*s){for(int i=0;i<s->N;i++){int c=0,M=s->cores[i]; if(!s->thermal){s->cap[i]=M;continue;}
    double Ts=(s->ope==2?21+s->off[i]:20+s->off[i]+1.0)+s->R[i]*s->idle[i],th=s->ope==1?s->th[i]+(s->kappa*2.0/sqrt(s->J[i])+s->marg):s->ope==2?gainf(s,i)+.01:1+s->nm; const double*D=(s->ope==2?s->dPt:s->dP)+i*NL;
    for(int m=M;m>0;m--)if(Ts+s->R[i]*th*D[m]<=s->lim){c=m;break;} if(s->thr<1){int z=(int)floor(s->thr*M+1e-9);if(c>z)c=z;} s->cap[i]=c;}}
static int sbin(double x){return x<=60?0:x<=360?1:x<=1440?2:3;}
void advance(Sim*s){int N=s->N;s->stepE=0;s->stepV=0;
  for(int c=0;c<CTRL;c++){double tm=s->t+s->t0,sw=1.0*sin(2*M_PI*fmod(tm,1440)/1440-M_PI/2);
    for(int i=0;i<N;i++){if(s->state[i]==2&&s->wk[i]<=s->t)s->state[i]=1;else if(s->state[i]==3&&s->wk[i]<=s->t)s->state[i]=0;}
    int m=0; for(int k=0;k<s->nr;k++){int j=s->rj[k]; if(s->end[j]<=s->t){Alloc*A=&s->al[j];for(int x=0;x<A->n;x++)s->used[A->h[x]]-=A->a[x];free(A->h);free(A->a);A->h=A->a=0;A->n=A->cap=0;int u=s->user[j];s->h1[u]=s->h2[u];s->h2[u]=s->runh[j];}else s->rj[m++]=j;} s->nr=m;
    while(s->nxt<s->n&&s->sub[s->nxt]<=s->t){int j=s->nxt++,u=s->user[j];double e=s->req[j]; if(s->h2[u]>=0){double h=s->h1[u]>=0?.5*(s->h1[u]+s->h2[u]):s->h2[u];e=dmin(e,h);} s->est[j]=dmax(1,e);s->q[s->nq++]=j;}
    schedule(s);
#ifdef EVENT   /* robustness test: wake hosts in the minute in which a job has to wait, not at the next control step */
    if(s->nq){double r,q;demand(s,&r,&q);if(oncap(s)<r+q)apply_capacity(s,r+q);}
#endif
    int sc=s->t>=s->WARM; double e=0,se=0,sn=0;int nn=0,hr=sc&&s->t%60==0;
    for(int i=0;i<N;i++){double g=gainf(s,i),dp=s->dP[i*NL+s->used[i]],dt=s->dPt[i*NL+s->used[i]],P=s->state[i]==1?s->idle[i]+g*dt:s->state[i]==2?.5*(s->idle[i]+s->pmax[i]):s->state[i]==3?s->idle[i]:PSLEEP;
      s->idles[i]=s->state[i]==1&&!s->used[i]?s->idles[i]+1:0; s->temp[i]+=((20+s->off[i]+sw)+s->Rt[i]*P-s->temp[i])/s->tau[i]; e+=P;
      if(sc){int v=s->temp[i]>TMAX; if(v){s->tviol++;s->vh[i]=1;s->vrun[i]++;if(s->vrun[i]>s->vmax)s->vmax=s->vrun[i];}else{if(s->vrun[i])s->vev++;s->vrun[i]=0;} if(s->temp[i]>s->tpeak)s->tpeak=s->temp[i]; if(s->state[i]>0){s->awk+=s->cores[i];s->hm++;}}
      int m=s->state[i]==1&&dp>0; double u=(double)s->used[i]/s->cores[i],du=fabs(u-s->pu[i]),y=P-s->idle[i]+s->noise[(size_t)s->t*N+i];
      if(s->state[i]==0){s->slp[i]++;s->ld[i]=0;} double er=fabs(s->th[i]*dp/dmax(dt,1)-g); if(m&&s->ld[i]==0&&sc){int b=sbin(s->slp[i]);s->rs[b][0]+=er*er;s->rn[b][0]++;}
      if(s->state[i]==1&&s->ld[i]>=15)s->slp[i]=0; if(m)s->ld[i]++; int jm=m&&du>.5&&sc; double lam=.99-.04*(1-exp(-5*du)); s->pu[i]=u;
      if(m){double Jn=lam*s->J[i]+dp*dp;s->th[i]+=dp*(y-dp*s->th[i])/Jn;s->J[i]=Jn; er=fabs(s->th[i]*dp/dmax(dt,1)-g); if(sc&&s->ld[i]==15){int b=sbin(s->slp[i]);s->rs[b][1]+=er*er;s->rn[b][1]++;} if(jm){s->js+=er*er;s->jn++;} if(hr){double a=dp/dmax(dt,1)-g;se+=er*er;sn+=a*a;nn++;}}}
    if(nn){s->therr+=sqrt(se/nn);s->nomerr+=sqrt(sn/nn);s->nherr++;}
    e/=6e4;s->stepE+=e;if(sc)s->E+=e; for(int k=0;k<s->nq;k++){int j=s->q[k];if(!s->viol[j]&&s->t-s->sub[j]>s->allow[j]){s->viol[j]=1;s->stepV++;}} s->t++;}
  set_caps(s); if(s->thermal)for(int i=0;i<N;i++)if(s->state[i]==1&&s->used[i]>s->cap[i]){int*f=s->f,F=0,*o=s->tmp;freev(s,f);f[i]=0;for(int k=0;k<N;k++)F+=f[k];
    for(int r=0;r<s->nr;r++){int j=s->rj[r];Alloc*A=&s->al[j];int x=getal(A,i);if(x<0)continue;int z=s->used[i]-s->cap[i];if(z<=0||F<=0)break;int k=z<A->a[x]?z:A->a[x];if(k>F)k=F;A->a[x]-=k;if(!A->a[x])delal(A,x);s->used[i]-=k;bump(s,k);s->end[j]+=TMIG;rankh(s,o);
      for(int y=0;y<N&&k>0;y++){int h=o[y],g=f[h]<k?f[h]:k;if(g>0){addal(A,h,g);f[h]-=g;F-=g;s->used[h]+=g;k-=g;}}}}}
void fc_alive(Sim*s,int tr,int d,double*out){memset(out,0,KH*sizeof(double));
  for(int k=0;k<s->nr;k++){int j=s->rj[k];double r=tr?s->end[j]-s->t:s->start[j]+s->est[j]-s->t; if(r<=0)r=dmax(15,.5*(s->t-s->start[j])); for(int h=0;h<KH;h++)if(r>(h+1)*CTRL)out[h]+=s->p[j];}
  for(int k=0;k<s->nq;k++){int j=s->q[k];double L=dmax(tr?s->run[j]:s->est[j],1)+d*CTRL;for(int h=0;h<KH;h++)if(L>(h+1)*CTRL)out[h]+=s->p[j];}}
#define NN(c,k) ((c)*KH+(k))
#define OO(c,k) (3*KH+(c)*KH+(k))
#define BB(k) (6*KH+(k))
void mpc_init(Sim*s,const double*sig){void*H=s->H=Highs_create();Highs_setBoolOptionValue(H,"output_flag",0);Highs_setIntOptionValue(H,"threads",1);double inf=Highs_getInfinity(H),dt=CTRL/60.;int f=0;memcpy(s->sig,sig,sizeof(s->sig));
  for(int c=0;c<3;c++){while(s->type[f]!=c)f++;s->lpidle[c]=s->idle[f];s->lppk[c]=s->idle[f]+s->dP[f*NL+NL-1];}
  for(int c=0;c<3;c++)for(int k=0;k<KH;k++){Highs_addVar(H,0,s->ntype[c]);Highs_changeColCost(H,NN(c,k),(s->lpidle[c]-PSLEEP)*dt);}
  for(int c=0;c<3;c++)for(int k=0;k<KH;k++){Highs_addVar(H,0,inf);Highs_changeColCost(H,OO(c,k),(.5*(s->lppk[c]+s->lpidle[c])-s->lpidle[c])*s->W/60.);}
  for(int k=0;k<KH;k++)Highs_addVar(H,0,inf); s->d=(s->W+CTRL-1)/CTRL; double v[64];HighsInt ix[64];
  for(int c=0;c<3;c++)for(int k=0;k<KH;k++){if(k){ix[0]=NN(c,k);ix[1]=NN(c,k-1);ix[2]=OO(c,k);v[0]=1;v[1]=v[2]=-1;Highs_addRow(H,-inf,0,3,ix,v);}else{ix[0]=NN(c,0);ix[1]=OO(c,0);v[0]=1;v[1]=-1;Highs_addRow(H,-inf,0,2,ix,v);}}
  NEW(s->nzr,KH*64);NEW(s->nzc,KH*64);NEW(s->nzt,KH*64);NEW(s->nzv,KH*64);s->nnz=0;s->capr0=3*KH;
  for(int k=0;k<KH;k++){int n=0;for(int c=0;c<3;c++){ix[n]=NN(c,k);v[n++]=1;}for(int c=0;c<3;c++)for(int j=k-s->d+1>0?k-s->d+1:0;j<=k;j++){ix[n]=OO(c,j);v[n++]=-1;}
    for(int x=0;x<n;x++){s->nzr[s->nnz]=3*KH+k;s->nzc[s->nnz]=ix[x];s->nzt[s->nnz]=(ix[x]%(3*KH))/KH;s->nzv[s->nnz++]=v[x];} ix[n]=BB(k);v[n++]=1;Highs_addRow(H,0,inf,n,ix,v);} s->cbset=0;}
double mpc(Sim*s,double rho,double mu,const double*arr,int tr){void*H=s->H;double inf=Highs_getInfinity(H),A[KH],D[KH],r,q,tot=0,cb[3]={0},sol[7*KH];int on[3]={0};
  fc_alive(s,tr,s->d,A);demand(s,&r,&q);for(int i=0;i<s->N;i++){tot+=s->cap[i];cb[s->type[i]]+=s->cap[i];if(s->state[i]==1||s->state[i]==2)on[s->type[i]]++;}
  D[0]=r+q+rho*s->sig[0];for(int k=1;k<KH;k++)D[k]=A[k-1]+arr[k-1]+rho*s->sig[k-1];
  for(int k=0;k<KH;k++){D[k]=dmin(D[k],tot);for(int i=0;i<s->N;i++)if(s->state[i]==2&&s->wk[i]>s->t+k*CTRL)D[k]+=s->cap[i];}
  double mx=0;for(int c=0;c<3;c++){cb[c]/=s->ntype[c];mx=dmax(mx,fabs(cb[c]-s->cb[c]));Highs_changeRowBounds(H,c*KH,-inf,on[c]);}
  if(!s->cbset||mx>.02){s->cbset=1;memcpy(s->cb,cb,sizeof cb);for(int x=0;x<s->nnz;x++)Highs_changeCoeff(H,s->nzr[x],s->nzc[x],s->nzv[x]*cb[s->nzt[x]]);}
  for(int k=0;k<KH;k++){Highs_changeRowBounds(H,s->capr0+k,dmax(D[k],0),inf);Highs_changeColCost(H,BB(k),mu);}
  Highs_run(H);Highs_getSolution(H,sol,0,0,0);s->nlp++;double a=0;for(int c=0;c<3;c++)a+=sol[NN(c,0)]*s->cb[c];return dmax(a,r+q);}
Sim*create(const int*ip,const double*dp,int*type,int*cores,double*idle,double*pmax,double*dP,double*dPt,double*R,double*Rt,double*tau,double*off,double*phase,double*g0,double*noise,double*sub,double*run,double*runh,double*req,double*allow,int*p,int*user,double*h1,double*h2){
  Sim*s;NEW(s,1);s->N=ip[0];s->n=ip[1];s->T=ip[2];s->WARM=ip[3];s->W=ip[4];s->slpt=ip[5];s->order=ip[6];s->thermal=ip[7];s->ope=ip[8];s->cons=ip[9];s->rk=ip[10];for(int c=0;c<3;c++)s->ntype[c]=ip[11+c];
  s->lim=dp[0];s->thr=dp[1];s->kappa=dp[2];s->marg=dp[3];s->nm=dp[4];s->t0=dp[5];s->rate=dp[6];s->ga=dp[7];double th0=dp[8];
#define S(x) s->x=x
  S(type);S(cores);S(idle);S(pmax);S(dP);S(dPt);S(R);S(Rt);S(tau);S(off);S(phase);S(g0);S(noise);S(sub);S(run);S(runh);S(req);S(allow);S(p);S(user);S(h1);S(h2);int N=s->N,n=s->n;
  NEW(s->used,N);NEW(s->state,N);NEW(s->cap,N);NEW(s->f,N);NEW(s->ord,N);NEW(s->tmp,N);NEW(s->sc,N);NEW(s->key,N);NEW(s->wk,N);NEW(s->temp,N);NEW(s->th,N);NEW(s->J,N);NEW(s->pu,N);NEW(s->idles,N);NEW(s->vrun,N);NEW(s->vh,N);NEW(s->slp,N);NEW(s->ld,N);
  NEW(s->start,n);NEW(s->end,n);NEW(s->est,n);NEW(s->viol,n);NEW(s->al,n);NEW(s->rj,n);NEW(s->q,n);
  for(int i=0;i<N;i++){s->state[i]=1;s->temp[i]=20+off[i]+R[i]*idle[i];s->th[i]=th0;s->J[i]=100;s->ld[i]=99;}for(int j=0;j<n;j++)s->start[j]=s->end[j]=INFINITY;set_caps(s);return s;}
void destroy(Sim*s){if(s->H)Highs_destroy(s->H);for(int j=0;j<s->n;j++){free(s->al[j].h);free(s->al[j].a);}
  void*v[]={s->used,s->state,s->cap,s->f,s->ord,s->tmp,s->sc,s->key,s->wk,s->temp,s->th,s->J,s->pu,s->idles,s->vrun,s->vh,s->slp,s->ld,s->start,s->end,s->est,s->viol,s->al,s->rj,s->q,s->nzr,s->nzc,s->nzt,s->nzv};for(int i=0;i<(int)(sizeof v/sizeof*v);i++)free(v[i]);free(s);}
/* method 0 always, 1 timeout, 2 reactive, 3 forecast rule, 4 MPC */
void episode(Sim*s,int method,double a,double b,const double*arr,int tr){double r,q;long i0=(long)(s->t0/CTRL);const double z[KH]={0};
  while(s->t<s->T){const double*F=arr?arr+((s->t/CTRL)*KH):z; if(method==1){timeout(s,a);advance(s);continue;} double tgt=1e9; if(method>1)demand(s,&r,&q);
    if(method==2||method==3){double C=0;for(int i=0;i<s->N;i++)C+=s->cap[i];tgt=r+q+a*C;if(method==3)tgt+=F[(s->W+CTRL-1)/CTRL-1];} else if(method==4)tgt=mpc(s,a,b,F,tr);
    apply_capacity(s,tgt);advance(s);}(void)i0;}
double capsum(Sim*s){double C=0;for(int i=0;i<s->N;i++)C+=s->cap[i];return C;}
void obs(Sim*s,const double*arr,float*o){double C=0,r,q,al[KH],on=0,fr=0,w=0;for(int i=0;i<s->N;i++){C+=s->cores[i];if(s->state[i]==1||s->state[i]==2){on+=s->cap[i];fr+=s->cap[i]-s->used[i];}}demand(s,&r,&q);fc_alive(s,0,0,al);
  for(int k=0;k<s->nq&&k<50;k++)w=dmax(w,s->t-s->sub[s->q[k]]);double d=(s->t+s->t0)/1440*2*M_PI;
  double v[14]={r/C,dmin(q/C,3),on/C,fr/C,al[0]/C,al[5]/C,al[11]/C,arr[0]/C*5,arr[5]/C*3,arr[11]/C*3,dmin(s->nq/50.,3),dmin(w,120)/60,sin(d),cos(d)};for(int i=0;i<14;i++)o[i]=v[i];}
void results(Sim*s,double*o,double*start){int vh=0;for(int i=0;i<s->N;i++){vh+=s->vh[i];if(s->vrun[i])s->vev++;}double v[]={s->E,s->nmig,s->nwake,s->tviol,s->tpeak,100.*vh/s->N,s->vev,s->vmax,s->hm,s->nherr?s->therr/s->nherr:0,s->nherr?s->nomerr/s->nherr:0,s->awk,s->nlp,s->stepE,s->stepV,s->t};
  memcpy(o,v,sizeof v);int k=16;for(int b=0;b<4;b++)for(int c=0;c<2;c++){o[k++]=s->rs[b][c];o[k++]=s->rn[b][c];}o[k++]=s->js;o[k++]=s->jn;if(start)memcpy(start,s->start,s->n*sizeof(double));}
double get(Sim*s,int w){return w==0?s->t:w==1?s->stepE:s->stepV;}
