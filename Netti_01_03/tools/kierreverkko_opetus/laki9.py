"""Hidastuminen kaukopään ikkunan sisältä kierteen suuruuden mukaan (ei heittopäätä, ei valintaharhaa): havaitut kulmat (rata+jäännös), robusti sovitus th0+om*tau_C(t)."""
import vanha_laki
import sys; sys.path.insert(0,'/home/claude/kivenseuranta/Netti_01_03')
import numpy as np,pickle,pandas as pd,os,kierreverkko as K,arvio_yt as ay
cs=np.arange(-.03,.1501,.0075); O=[]
for n in list(ay.YT)+['Turku_5hqF']:
    f=next((f'S_{n}_{w}.pkl' for w in('gF','g3') if os.path.exists(f'S_{n}_{w}.pkl')),None)
    if f is None: continue
    D=pickle.load(open(f'keruu/{n}.pkl','rb'))['heitot']; torm={h:(x['kauko'] or {}).get('f_tormays') for h,x in D.items()}; del D
    for s in pickle.load(open(f,'rb')):
        if s['paa']!='f' or not(s['nw']>=30 and s['med']<4.5 and s['inl']>.8 and s['T']>4) or torm.get(s['h']): continue
        t,Y=s['t'],s['Y']; v=K.vauhti(t,Y); o=(v>.15)&(s['luot']>.5)&(abs(s['res'])<25)
        if o.sum()<30: continue
        ku=np.unwrap(np.radians(s['kulma'])*2)/2*180/np.pi
        y=(ku+s['res'])[o]; ref=float(t[o].mean()); L=[]; oms=[]
        for c in cs:
            x=np.interp(t[o],t,vanha_laki.kiertoaika(t,np.maximum(v,.12),ref,C=c)); w=np.ones(o.sum())
            for _ in range(8): X=np.stack([np.ones_like(x),x],1); b=np.linalg.lstsq(X*np.sqrt(w)[:,None],y*np.sqrt(w),rcond=None)[0]; e=abs(y-X@b); w=1/np.maximum(1,e/2.5)
            L.append(np.where(e<2.5,e*e/2,2.5*e-3.1).sum()/6.25); oms.append(b[1])
        L=np.array(L); O.append(dict(peli=n,h=s['h'],om=abs(oms[int(np.argmin(L))]),om0=abs(s['om_itse']),J=L-L.min(),T=s['T'],v0=v[o][0],n=int(o.sum())))
O=pd.DataFrame(O); O.to_pickle('laki9.pkl'); print('sarjoja',len(O)); rng=np.random.default_rng(0); O['q']=pd.cut(O.om0,[5,15,25,35,50,70,300])
def hieno(M): f=M.sum(0); k=int(np.clip(f.argmin(),1,len(cs)-2)); a,b,c=f[k-1:k+2]; return cs[k]+.00375*(a-c)/max(a-2*b+c,1e-9)
for q,g in O.groupby('q',observed=True):
    M=np.minimum(np.stack(g.J.values)/6,4.); b=[hieno(M[rng.integers(0,len(M),len(M))]) for _ in range(300)]; print('kierre kaukopäässä',q,'n',len(g),'C %.4f (%.4f-%.4f)'%(hieno(M),*np.percentile(b,[5,95])))
