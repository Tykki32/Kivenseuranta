"""Päiden sopu eri heittopään aloitushetkillä: python3 arvio4.py paino1,paino2 peli1,peli2 [etu1,etu2,...] ; etu = kuinka paljon ennen ohjelman irrotushetkeä mittaus saa alkaa (s)"""
import sys; sys.path[:0]=['/home/claude/tyo','/home/claude/tyo/app']; import numpy as np,os,pickle,opeta as op,pandas as pd,koe_ikkuna as ki,arvio2 as a2; from koe_ikkuna import C; import kierreverkko as K, opeta4 as o4
PK=K.PAINOT_KIVI; K.PAINOT_KIVI='/ei'      # arvio4 syöttää valmiit jakaumat ilman kuvia
def data(w,n):
    f=f'pv_{w}_{n}.pkl'
    if os.path.exists(f): return pickle.load(open(f,'rb'))
    S=[s for s in o4.sarjat(n,2.0) if s['kivi']]; P=dict(np.load(w+'.npz')); q=np.concatenate([op.ennusta(P,np.concatenate([s['K'] for s in S[i:i+60]])) for i in range(0,len(S),60)]); a=0; D={}
    for s in S: D[s['h'],s['paa']]=dict(t=s['t'],Y=s['Y'],p=q[a:a+len(s['t'])],vari=s['vari'],ti=s['ti']); a+=len(s['t'])
    pickle.dump(D,open(f,'wb')); return D
def mit(s,kauko,etu):
    g=np.ones(len(s['t']),bool) if kauko else s['t']>=s['ti']-etu
    if g.sum()<8: return None
    C['s']=dict(p=s['p'][g]); r=K.arvioi(None,s['vari'],[(t,i,0.,y,i,0,0) for i,(t,y) in enumerate(zip(s['t'][g],s['Y'][g]))],-1e9,kauko=kauko); return None if 'virhe' in r else r
def taulu(w,n,etu,F={}):
    D=data(w,n); o=[]
    for h in sorted({h for h,_ in D}):
        if (h,'n') not in D or (h,'f') not in D: continue
        a=mit(D[h,'n'],False,etu); k=(w,n,h); F[k]=F[k] if k in F else mit(D[h,'f'],True,0); b=F[k]
        if a is None or b is None: continue
        v1,v2,dt=a['vauhti'],b['vauhti'],b['t_keski']-a['t_keski']; iv=np.log(v1/v2)/((v1-v2)/dt) if abs(v1-v2)>.05 else dt/v1; o.append((n,h,a['omega_deg_s'],b['omega_deg_s'],iv,bool(a['varma']),bool(b['varma']),a['omega_sd_deg_s'],b['omega_sd_deg_s'],a['ruutuja_puhdas']))
    t=pd.DataFrame(o,columns='n h a f iv va vf sa sf nn'.split())
    if not n.startswith('Turku'):
        x=a2.parit([n],'z4'); x=x[x.osa==n].set_index('h'); ok=x.index[((x.torm>1.5)|x.torm.isna())]; t=t[t.h.isin(ok)]
    elif n=='Turku_U': W=pd.read_pickle('vaarat.pkl'); t=t[~t.h.isin(set(W[W.vaara].h))]
    return t
def luku(t):
    s=np.sign(t.a)==np.sign(t.f); e=np.minimum(np.where(s,abs(K.kierre_myohemmin(t.a.values,t.iv.values)-abs(t.f.values)),60),60); y=~s|(e>.25*abs(t.f)); return f'n {len(t):3d} väärä {int((~s).sum()):2d} yli25 {np.mean(y):4.0%} med {np.median(e):4.1f} ka {e.mean():4.1f}'
if __name__=='__main__':
    E=[float(x) for x in sys.argv[3].split(',')] if len(sys.argv)>3 else [0.]
    for n in sys.argv[2].split(','):
        for w in sys.argv[1].split(','):
            for e in E: t=taulu(w,n,e); v=t[t.va&t.vf]; print(f'{n:12s} {w:4s} etu {e:.1f} | kaikki {luku(t)} | varmat {luku(v)} | lähi sd {t.sa.median():.1f} ruutuja {t.nn.median():.0f}',flush=True)
