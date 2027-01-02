import pandas as pd,numpy as np
from scipy.optimize import minimize
def L(f): t=pd.read_pickle(f'sopu_{f}_g3.pkl'); t['peli']=f; return t
A=pd.concat([L(f) for f in ('Saarelainen','10','15')]); B=pd.concat([L(f) for f in ('Matarmaa','Video1','Hakkinen')])
def puhdas(t): g=t[t.hyva&(t.vn*t.vf>0)&(t.torm.fillna(99)>1.5)&(t.T_f>1)&(abs(t.vn)>15)].copy(); g['iv']=g.law/.0184; return g
def enn(on,iv,C,p): 
    if abs(p-1)<1e-6: return on*np.exp(-C*iv)
    u=(on/60)**(1-p)-(1-p)*C*iv; return 60*np.maximum(u,1e-6)**(1/(1-p))
def kust(g,C,p,b=0.): r=np.log(abs(g.vf)/enn(abs(g.vn),g.iv,C,p))+b; return r
hub=lambda r,k=.12: np.where(abs(r)<k,r*r/2,k*abs(r)-k*k/2).sum()/k/k
a,b=puhdas(A),puhdas(B); print('n',len(a),len(b))
for nm,x,y in (('A->B',a,b),('B->A',b,a)):
    for p in (1.,.75,.5,0.):
        f=minimize(lambda q:hub(kust(x,q[0],p)),[.02],method='Nelder-Mead'); r=kust(y,f.x[0],p); print(nm,'p=%.2f C=%.4f sov %.1f | testi %.1f rob_sd %.3f med %.3f'%(p,f.x[0],f.fun,hub(r),1.4826*np.median(abs(r-np.median(r))),np.median(r)))
    f=minimize(lambda q:hub(kust(x,q[0],q[1])),[.02,.8],method='Nelder-Mead'); print('   vapaa p: C=%.4f p=%.2f'%tuple(f.x))
g=pd.concat([a,b]); rng=np.random.default_rng(0); bo=[]
for _ in range(200): x=g.iloc[rng.integers(0,len(g),len(g))]; bo.append(minimize(lambda q:hub(kust(x,q[0],q[1])),[.02,.8],method='Nelder-Mead').x)
print('kaikki: C, p (5/50/95 %)',np.percentile(bo,[5,50,95],0).round(4).tolist())
dt=g.iv*0; r=np.log(abs(g.vf)/abs(g.vn)); T=pd.concat([A,B]).loc[g.index] if False else None
