"""Laki dω/dt = -(A + Bω)/v. Virheet molemmissa päissä (°/s), ei ehdollistusta mitattuun kierteeseen. Vertailu: A=0 (nykyinen) ja B=0. Peli kerrallaan sivussa; pelikohtainen kerroin s pelin muista heitoista."""
import numpy as np,pandas as pd,laki5 as L,arvio_yt as ay
from scipy.optimize import minimize,minimize_scalar
G=[]
for n,yt in {**ay.YT,'Turku_5hqF':'5hqF4JGuYEo'}.items():
    t=L.parit(n,yt)
    if t is None: continue
    g=t[t.hyva&(t.torm.fillna(99)>1.5)&(t.T_f>1)&(t.v2>.1)&(t.v1>t.v2)].copy(); g['peli']=n.split('_')[0] if n.endswith('_b') else n; G.append(g)
A=pd.concat(G,ignore_index=True); A['s']=np.sign(A.vn); A['a']=abs(A.vn); A['b']=A.vf*A.s; A=A[A.a>8].reset_index(drop=True)   # b<0 = suunta eri
def F(b,iv,p,k=1.):   # kaukopään kierteestä heittopään kierre
    a_,b_=np.maximum(p,1e-5)*k; E=np.exp(b_*iv); return (np.maximum(b,0)+a_/b_)*E-a_/b_,E
def nll(p,g,k=1.):
    f,E=F(g.b.values,g.iv.values,np.array(p),k); d=g.a.values-f; s=np.sqrt(3.5**2+(1.5*E)**2+(.22*(f-np.maximum(g.b.values,0)))**2); z=d/s; return np.log(s)+2.5*np.log1p(z*z/4)
def sovita(g,m):
    if m=='A+B': r=minimize(lambda q:nll(np.exp(q),g).sum(),[np.log(.5),np.log(.013)],method='Nelder-Mead'); return np.exp(r.x)
    i=0 if m=='A' else 1; r=minimize_scalar(lambda q:nll([np.exp(q),1e-5] if i==0 else [1e-5,np.exp(q)],g).sum(),bounds=(-7,2),method='bounded'); return np.array([np.exp(r.x),1e-5]) if i==0 else np.array([1e-5,np.exp(r.x)])
def pelik(p,g): return np.exp(minimize_scalar(lambda q:nll(p,g,np.exp(q)).sum()+q*q/2/.25**2,bounds=(-1.2,1.2),method='bounded').x)
if __name__=='__main__':
    print('heittoja',len(A),'pelejä',A.peli.nunique(),'suunta eri',(A.b<0).sum()); rng=np.random.default_rng(0); gp=A.peli.values; k=np.zeros(len(A),int)
    for p in np.unique(gp): m=np.where(gp==p)[0]; k[m]=rng.permutation(len(m))%5
    for m in ('B','A','A+B'):
        d1=np.zeros(len(A)); d2=d1.copy(); l1=d1.copy(); l2=d1.copy()
        for p in np.unique(gp):
            q=sovita(A[gp!=p],m); b=gp==p; d1[b]=A.a[b]-F(A.b[b].values,A.iv[b].values,q)[0]; l1[b]=nll(q,A[b])
            for j in range(5):
                a=b&(k!=j); c=b&(k==j); s=pelik(q,A[a]); d2[c]=A.a[c]-F(A.b[c].values,A.iv[c].values,q,s)[0]; l2[c]=nll(q,A[c],s)
        A['d_'+m]=d2; A['d1_'+m]=d1
        for nm,d,l in (('yhteinen',d1,l1),('pelikohtainen',d2,l2)): f=A.a-d; e=np.log(A.a/f.clip(lower=.5)); print('%-4s %-13s logl %.3f  |d| med %.2f p80 %.2f p90 %.2f  yli25%% %.1f %%'%(m,nm,l.mean(),*np.percentile(abs(d),[50,80,90]),100*((abs(e)>.25)|(A.b<0)).mean()))
        print('   parametrit',np.round(sovita(A,m),4))
    q=sovita(A,'A+B'); P=np.unique(gp); bo=[sovita(pd.concat([A[gp==x] for x in rng.choice(P,len(P))]),'A+B') for _ in range(60)]; print('A+B 90 %',np.percentile(bo,[5,95],axis=0).round(4).tolist()); print('pelien kerroin s',{p:round(float(pelik(q,A[gp==p])),2) for p in P})
    A['q']=pd.cut(A.a,[0,25,35,45,60,80,110,400])
    for m in('d1_B','d1_A+B'): print(m,A.groupby('q',observed=True)[m].agg(['size','median',lambda x:1.4826*np.median(abs(x-x.median()))]).round(1).T.to_string())
    A.to_pickle('laki10.pkl')
