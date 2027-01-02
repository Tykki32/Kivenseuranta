"""Pidemmän näkyvän matkan hyöty: python3 arvio6.py paino peli ; sama aineisto rajattuna vanhoihin rajoihin ja kokonaan."""
import sys; sys.path[:0]=['/home/claude/tyo','/home/claude/tyo/app']; import numpy as np,arvio4 as A,pickle,mittaa as m,os
def yhdista(ulos,osat):
    D=None
    for i,o in enumerate(osat):
        d=pickle.load(open(f'keruu/{o}.pkl','rb'))
        if i: d['heitot']={k+1000*i:dict(v,tunnus=k+1000*i) for k,v in d['heitot'].items()}
        if D is None: D=d
        else: D['leikkeet']+=d['leikkeet']; D['heitot'].update(d['heitot'])
    pickle.dump(D,open(f'keruu/{ulos}.pkl','wb'),protocol=4); return D
def raja(D,yn,yf): 
    O={}
    for k,s in D.items(): g=s['Y']<=(yn if k[1]=='n' else yf); O[k]=dict(s,t=s['t'][g],Y=s['Y'][g],p=s['p'][g])
    return {k:s for k,s in O.items() if len(s['t'])>=8}
if __name__=='__main__':
    w=sys.argv[1]
    for n in sys.argv[2].split(','):
        D=A.data(w,n); X=[(s['Y'][-1],s['t'][-1]-s['ti']) for k,s in D.items() if k[1]=='n']; Z=[(s['Y'][0],s['t'][-1]-s['t'][0]) for k,s in D.items() if k[1]=='f']; print(n,'lähi loppuY %.0f irr->loppu %.2f s'%tuple(np.median(X,0)),'kauko alkuY %.0f kesto %.2f s'%tuple(np.median(Z,0))); v0=A.data; T={}
        for nm,yn,yf in(('vanhat rajat',800,720),('lähi 900',900,720),('lähi 1000',1000,720),('lähi 1150',2000,720),('kauko 1150',2000,2000)):
            R=raja(D,yn,yf); A.data=lambda w_,n_:R
            for e in(0.,.6): t=A.taulu(w,n,e); v=t[t.va&t.vf]; T[nm,e]=v; print(f'   {nm:14s} etu {e:.1f} | kaikki {A.luku(t)} | varmat {A.luku(v)} | lähi sd {t.sa.median():.1f} kauko sd {t.sf.median():.1f}',flush=True)
        A.data=v0; b=set.intersection(*[set(v.h) for v in T.values()]); print('   samat heitot',len(b)); [print('     ',k,A.luku(v[v.h.isin(b)])) for k,v in T.items()]
