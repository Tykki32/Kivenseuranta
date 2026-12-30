"""NIMI.pkl + NIMI_b.pkl -> NIMI.pkl (alkuosa talteen NIMI_a.pkl)."""
import pickle,os,sys
for n in sys.argv[1:]:
    A,B,C=(f'keruu/{n}{x}.pkl' for x in ('_a','_b',''))
    if not os.path.exists(A): os.rename(C,A)
    a,b=pickle.load(open(A,'rb')),pickle.load(open(B,'rb')); assert a['fps']==b['fps']
    raja=min([h['f_alku'] for h in b['heitot'].values()],default=1e12); H={k:h for k,h in a['heitot'].items() if h['f_alku']<raja-150}; m=max(H)+1000 if all(isinstance(k,int) for k in H) else None
    HB={}
    for k,h in b['heitot'].items(): kk=(k+m) if m is not None else f'b{k}'; h=dict(h,tunnus=kk); HB[kk]=h
    L=[s for s in a['leikkeet'] if s['f'][0]<raja]+b['leikkeet']; a.update(heitot={**H,**HB},leikkeet=L,valmis=True); pickle.dump(a,open(C,'wb'),protocol=4); print(n,'heittoja',len(H),'+',len(HB),'sarjoja',len(L))
