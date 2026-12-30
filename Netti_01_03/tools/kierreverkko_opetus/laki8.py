"""Voiko hidastumislakia tarkentaa? Kaikki 19 peliä, peli kerrallaan sivussa + pelikohtainen kerroin opitaan pelin muista heitoista (kuten laki6)."""
import pandas as pd,numpy as np,laki5 as L
A=pd.read_pickle('laki_parit_kaikki.pkl'); A['a']=(A.v1-A.v2)/A.dt; A['g']=np.sqrt(abs(A.vn*A.vf)); rng=np.random.default_rng(1)
def I(p):  # int dt / v^p, v lineaarinen
    x=1-p; return np.where(abs(x)<1e-6,np.log(A.v1/A.v2)/A.a,(A.v1**x-A.v2**x)/(x*A.a))
M={'C/v':[A.iv],'1/v^0.5':[I(.5)],'1/v^1.5':[I(1.5)],'1/v^2':[I(2.)],'C/v + vakio':[A.iv,A.dt],'C/v + kitka/om':[A.iv,A.iv*60/A.g],'C/v + om':[A.iv,A.iv*A.g/60],'C/v + v1':[A.iv,A.iv*(A.v1-2.2)],'C/v + kierrematka':[A.iv,A.g*A.dt/360],'C/v,om,v1':[A.iv,A.iv*60/A.g,A.iv*(A.v1-2.2)],'C/v + vari':[A.iv,A.iv*(A.vari=='punainen')],'C/v + leveys':[A.iv,np.log(A.v1/A.v2)]}
g=A.peli.values; r=A.r.values; w0=np.ones(len(A)); k=np.zeros(len(A),int)
for p in np.unique(g): m=np.where(g==p)[0]; k[m]=rng.permutation(len(m))%5
for nm,X in M.items():
    X=np.array(X,float).T; e=np.zeros(len(A)); e2=e.copy()
    for p in np.unique(g):
        q=L.sov(X[g!=p].T,r[g!=p]); b=g==p; f=X@q; e[b]=(r-f)[b]
        for j in range(5):
            a=b&(k!=j); c=b&(k==j); s=L.sov([f[a]],r[a])[0]; w=a.sum()/(a.sum()+10); e2[c]=(r-(w*s+1-w)*f)[c]
    h=lambda x:'häviö %.3f |e| med %.3f yli25 %.1f%%'%(L.hub(x).mean(),np.median(abs(x)),100*(abs(x)>.25).mean())
    print('%-20s yhteinen: %s | pelikohtainen: %s | %s'%(nm,h(e),h(e2),np.round(L.sov(X.T,r),4)))
    if nm=='C/v': A['e']=e2
A['q']=pd.cut(A.g,[0,20,30,40,50,60,80,400]); print(A.groupby('q',observed=True).e.agg(['size','median',lambda x:1.4826*np.median(abs(x-x.median()))]).round(3).to_string())
A['q']=pd.cut(A.iv,[0,4,8,12,16,20,40]); print(A.groupby('q',observed=True).e.agg(['size','median',lambda x:1.4826*np.median(abs(x-x.median()))]).round(3).to_string())
A['q']=pd.cut(A.v1,[0,1.8,2.,2.2,2.4,3,5]); print(A.groupby('q',observed=True).e.agg(['size','median',lambda x:1.4826*np.median(abs(x-x.median()))]).round(3).to_string())
