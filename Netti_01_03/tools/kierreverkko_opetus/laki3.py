import pickle,numpy as np,sys
from laki2 import Cg,Q
o=[x for f in sys.argv[1:] for x in pickle.load(open(f,'rb'))]; om=np.array([x['om'] for x in o]); T=np.array([x['T'] for x in o]); J=np.array([x['J'] for x in o]); print('sarjoja',len(o),'T med %.1f'%np.median(T),'om',np.percentile(om,[10,50,90]).round(),'v',np.percentile([x['v'] for x in o],[10,50,90]).round(2))
J=J-J.min((1,2),keepdims=True); J=np.minimum(J,8.)   # robusti
def tot(c,q,p,m=slice(None)):
    a=Q.index(q); ce=np.clip(c*(om/60)**(p-1),0,Cg[-1]); return np.array([np.interp(ce[i],Cg,J[i,a]) for i in range(len(o))])[m]
cs=np.r_[np.arange(0,.08,.002)]
print('ei hidastumista %.1f'%tot(0,1.,1.).sum())
for q in Q:
    for p in (0.,.5,1.): v=[tot(c,q,p).sum() for c in cs]; i=int(np.argmin(v)); print('q=%.1f p=%.1f paras c=%.3f J=%.1f'%(q,p,cs[i],v[i]),end=' | ')
    print()
rng=np.random.default_rng(0)
for q,p in ((1.,1.),(1.,.5),(.5,1.),(1.5,1.)):
    M=np.array([tot(c,q,p) for c in cs]); b=[cs[M[:,rng.integers(0,len(o),len(o))].sum(1).argmin()] for _ in range(300)]; print('q',q,'p',p,'c boot',np.percentile(b,[5,50,95]).round(4))
print('c=0.0184 q=1 p=1: %.1f'%tot(.0184,1.,1.).sum(),' k=0.021: %.1f'%tot(.021,0.,1.).sum())
