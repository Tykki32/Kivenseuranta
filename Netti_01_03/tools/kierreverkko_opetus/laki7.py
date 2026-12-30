"""C kaukopään ikkunan SISÄLTÄ (ei heittopään tietoa): kiertorata th0 + om*tau_C(t), J minimoidaan om, th0 yli; summa heitoista. Vertailu päiden välisestä suhteesta saatuun C:hen."""
import vanha_laki
import sys; sys.path.insert(0,'/home/claude/kivenseuranta/Netti_01_03')
import numpy as np,pickle,pandas as pd,kierreverkko as K,opeta as op
cs=np.arange(0,.081,.005); rng=np.random.default_rng(0); w_={'Turku_N6':'tL','Turku_bLgm':'tL'}
for a in sys.argv[1:]:
    n,w=a.split(':'); S=pickle.load(open(f'S_{n}_{w}.pkl','rb')); D=pickle.load(open(f'keruu/{n}.pkl','rb')) ; JJ=[]; P=dict(np.load(w+'.npz'))
    torm={h:(x['kauko'] or {}).get('f_tormays') for h,x in D['heitot'].items()}; fps=D['fps']
    for s in S:
        if s['paa']!='f' or not(s['nw']>=30 and s['med']<4 and s['inl']>.8 and s['T']>4) or abs(s['omega'])<15 or torm.get(s['h']): continue
        t,Y=s['t'],s['Y']; v=K.vauhti(t,Y); o=v>.15; 
        if o.sum()<30: continue
        t0,v0=t[o],v[o]; p=s['p'][o] if 'p' in s else op.ennusta(P,s['K'][o]); i=np.unique(np.linspace(0,len(t0)-1,90).astype(int)); R=K._rangaistus(p[i]); ref=float(t0.mean()); om=s['omega']*np.linspace(.6,1.4,161); L=[]
        for c in cs: tau=np.interp(t0[i],t0,vanha_laki.kiertoaika(t0,v0,ref,C=c)); L.append(K._pinta(R,tau,om).min()*min(1,60/len(i)))
        JJ.append(np.array(L)-min(L))
    J=np.minimum(np.array(JJ),6.); par=lambda M:cs[M.sum(0).argmin()] if len(M) else np.nan
    def hieno(M): f=M.sum(0); k=int(np.clip(f.argmin(),1,len(cs)-2)); a,b,c=f[k-1:k+2]; return cs[k]+.0025*(a-c)/max(a-2*b+c,1e-9)
    bo=[hieno(J[rng.integers(0,len(J),len(J))]) for _ in range(300)]; print('%-12s sarjoja %3d  C ikkunan sisältä %.4f  (%.4f-%.4f)'%(n,len(J),hieno(J),*np.percentile(bo,[5,95])),flush=True)
