"""Kielteiset esimerkit ("en näe kahvaa"): liu'un ruudut, joissa käsi on varmasti kahvalla, sekä käsin merkityt väärät kohteet. kerää(nimi) -> [(kuvat 80x80, nimi, h, laji)]"""
import numpy as np,mittaa as m,pseudo as ps,pandas as pd,pickle
OLETUS_IRR={'Turku_N6':1.6}      # irrotushetki on tässä pelissä vain oletus (hog-viivan tuntumassa): pidempi varoaika
def keraa(nimi,kork=14,raja=None,siemen=0):
    d=m.lataa(nimi); rng=np.random.default_rng(siemen); O=[]; W=set(pd.read_pickle('vaarat.pkl').query('vaara').h) if nimi=='Turku_U' else set()
    for h,n,f in m.jarjesta(d):
        t1=h['hog1_f']/d['fps'] if h['hog1_f'] else np.nan
        if raja is not None and not t1<raja: continue
        if n is not None and n.get('t_irr') is not None:
            w=np.where((n['t']<n['t_irr']-OLETUS_IRR.get(nimi,.5))&(n['t']>n['t_irr']-3.5)&(n['ulk']<.3))[0]
            if len(w)>=4:
                K,_=ps.keskita(n); w=w[np.unique(np.linspace(0,len(w)-1,kork).astype(int))]; O.append((K[w],nimi,h['tunnus'],'käsi'))
        if f is not None and h['tunnus'] in W and f['ulk'].min()<.3:
            w=np.where(f['ulk']<.3)[0]; K,_=ps.keskita(f); w=w[np.unique(np.linspace(0,len(w)-1,kork).astype(int))]; O.append((K[w],nimi,h['tunnus'],'väärä'))
    return O
if __name__=='__main__':
    import sys,cv2
    for n in sys.argv[1].split(','):
        O=keraa(n); print(n,{l:(sum(o[3]==l for o in O),sum(len(o[0]) for o in O if o[3]==l)) for l in('käsi','väärä')},flush=True); rng=np.random.default_rng(1); R=[]
        for l in('käsi','väärä'):
            q=[k for o in O if o[3]==l for k in o[0]]
            if len(q)>=36: R.append(np.vstack([np.hstack([q[i][12:68,12:68] for i in rng.permutation(len(q))[:18]]) for _ in range(2)]))
        cv2.imwrite(f'/tmp/kiel_{n}.png',cv2.resize(np.vstack(R),None,fx=1.6,fy=1.6))
