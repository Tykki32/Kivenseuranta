"""Mikä osa heittopään ikkunasta antaa parhaiten kaukopäähän sopivan kierteen? Havaitut kulmat = rata+jäännös."""
import vanha_laki
import numpy as np,pandas as pd,pickle,sys
sys.path.insert(0,'/home/claude/kivenseuranta/Netti_01_03'); import kierreverkko as K
S,t=pickle.load(open('harha_data.pkl','rb')); t=t[t.vn*t.vf>0].copy(); AA,B=.82,.0105
E=np.exp(B*t.iv); pred=((abs(t.vf)+AA/B)*E-AA/B).values; sg=np.sign(t.vn).values
def slope(s,m):
    o=m&(s['luot']>.4)&(abs(s['res'])<25)
    if o.sum()<8: return np.nan,np.nan
    x=s['t'][o]; tt=s['t']; v=K.vauhti(tt,s['Y']); tau=np.interp(x,tt,vanha_laki.kiertoaika(tt,v,s['ref'])); y=(np.unwrap(np.radians(s['kulma'])*2)/2*180/np.pi+s['res'])[o]; w=np.ones(len(x))
    for _ in range(10): X=np.stack([np.ones_like(tau),tau],1); b=np.linalg.lstsq(X*np.sqrt(w)[:,None],y*np.sqrt(w),rcond=None)[0]; e=abs(y-X@b); w=1/np.maximum(1,e/2)
    return b[1],x[-1]-x[0]
R={}
N=[S[a,h,'n'] for a,h in zip(t.osa,t.h)]
cuts={'kaikki':(0,9,0),'alusta -0.15':(.15,9,0),'alusta -0.3':(.3,9,0),'alusta -0.5':(.5,9,0),'lopusta -0.15':(0,9,.15),'lopusta -0.3':(0,9,.3),'viim. 0.7 s':(-.7,9,0),'viim. 1.0 s':(-1.,9,0),'ens. 0.7 s':(0,.7,0)}
for nm,(a,b,c) in cuts.items():
    r=[]
    for s in N:
        q=s['t']-s['t'][0]; T=q[-1]; m=(q>=(a if a>=0 else T+a))&(q<=min(b,T-c)); r.append(slope(s,m)[0])
    R[nm]=np.array(r)*sg-pred
Tn=np.array([s['T'] for s in N]); ok=np.isfinite(np.stack(list(R.values()))).all(0)
print('n',ok.sum())
for lo,hi in ((0,9),(0,1.1),(1.1,1.5),(1.5,9)):
    m=ok&(Tn>=lo)&(Tn<hi); print('ikkuna %.1f-%.1f n %d: '%(lo,hi,m.sum())+'  '.join('%s %.1f/%.1f (%+.1f)'%(k,np.median(abs(v[m]-np.median(v[m]))),np.percentile(abs(v[m]),80),np.median(v[m])) for k,v in R.items()))
# muuttuuko kierre ikkunan sisällä?
x=(R['ens. 0.7 s']-R['viim. 0.7 s'])[ok&(Tn>1.4)]; print('alku-loppu ero: mediaani %.1f, hajonta %.1f'%(np.median(x),1.4826*np.median(abs(x-np.median(x)))))
