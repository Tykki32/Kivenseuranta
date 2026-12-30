"""Hidastumismallien vertailu pelien välillä (yksi peli kerrallaan sivussa). r = ln(om_lähi/om_kauko)."""
import pandas as pd,numpy as np,os,pickle,arvio_yt as ay,sopu
from scipy.optimize import minimize
def parit(n,yt):
    f=next((f'S_{n}_{w}.pkl' for w in ('gF','g3','g1') if os.path.exists(f'S_{n}_{w}.pkl')),None)
    if f is None: return None
    c=f'parit5_{n}_{f[len(n)+3:-4]}.pkl'
    if os.path.exists(c): return pd.read_pickle(c)
    import pseudo as ps; S=pickle.load(open(f,'rb')); [s.update(hyva=ps.hyva(s)) for s in S]; t=sopu.taulu(S,yt,c=1.); D={(s['h'],s['paa']):s for s in S}
    t['v1']=[D[h,'n']['v'] for h in t.h]; t['v2']=[D[h,'f']['v'] for h in t.h]; t['dt']=[D[h,'f']['ref']-D[h,'n']['ref'] for h in t.h]; t['iv']=t.law; t.to_pickle(c); return t
hub=lambda r,k=.12: np.where(abs(r)<k,r*r/2,k*abs(r)-k*k/2)/k/k
MALLIT={'vakio %/s':lambda g:[g.dt],'C/v':lambda g:[g.iv],'om~v^k':lambda g:[np.log(g.v1/g.v2)],'C/v + v^k':lambda g:[g.iv,np.log(g.v1/g.v2)],'vakio + v^k':lambda g:[g.dt,np.log(g.v1/g.v2)]}
def sov(X,r):
    X=np.array(X).T; w=np.ones(len(r))
    for _ in range(30): b=np.linalg.lstsq(X*np.sqrt(w)[:,None],r*np.sqrt(w),rcond=None)[0]; e=abs(r-X@b); w=1/np.maximum(1,e/.12)
    return b
if __name__=='__main__':
    G=[]
    for n,yt in {**ay.YT,'Turku_5hqF':'5hqF4JGuYEo'}.items():
        t=parit(n,yt)
        if t is None: continue
        g=t[t.hyva&(t.vn*t.vf>0)&(t.torm.fillna(99)>1.5)&(abs(t.vn)>15)&(t.T_f>1)&(t.v2>.1)&(t.v1>t.v2)].copy(); g['peli']=n; g['r']=np.log(abs(g.vn/g.vf)); G.append(g)
    A=pd.concat(G,ignore_index=True); print('heittoja',len(A),'pelejä',A.peli.nunique())
    P=A.peli.unique(); T={}
    for m,f in MALLIT.items():
        v=[]; e=[]
        for p in P:
            a,b=A[A.peli!=p],A[A.peli==p]; q=sov(f(a),a.r.values); x=b.r.values-np.array(f(b)).T@q; v.append(hub(x).mean()); e.append(x)
        e=np.concatenate(e); T[m]=v; print('%-12s kertoimet %s  testihäviö %.3f  hajonta %.3f  yli 25 %%: %.1f %%'%(m,np.round(sov(f(A),A.r.values),4),np.mean(hub(e)),1.4826*np.median(abs(e-np.median(e))),100*np.mean(abs(e)>.25)))
    T=pd.DataFrame(T,index=P); T.insert(0,'n',A.groupby('peli').size().reindex(P)); T['k']=[sov([np.log(g.v1/g.v2)],g.r.values)[0] for p in P for g in [A[A.peli==p]]]; T['C']=[sov([g.iv],g.r.values)[0] for p in P for g in [A[A.peli==p]]]; print(T.round(3).to_string())
