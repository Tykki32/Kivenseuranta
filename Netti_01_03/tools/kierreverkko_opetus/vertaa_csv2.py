import sys; sys.path.insert(0,'/home/claude/tyo'); import vertaa_painot as vp,numpy as np,pandas as pd,kierreverkko as K,vertaa_uusi as v
w=sys.argv[1]; c=pd.read_csv('palvelin/THeE.csv'); S=vp.sarjat(); R=vp.aja(S,w); X=pd.read_pickle('vaarat.pkl'); W=set(X[X.vaara].h); O=pd.read_pickle('csv_vertailu.pkl'); O=O.loc[(O.dt.abs()<1.5)].copy()
c=c.set_index('heitto'); A=[]
for r in O.itertuples():
    q=c.loc[r.csv]; 
    m=lambda x:None if not x or 'virhe' in x else (x['t_keski'],np.radians(x['omega_deg_s']),np.radians(x['omega_sd_deg_s']),bool(x['varma']))
    mn,mf=m(R.get((r.h,'n'))),m(R.get((r.h,'f')))
    if not np.isfinite(q.hog_hog_s) or (mn is None and mf is None): continue
    if not((mn and mn[3]) or (mf and mf[3])): continue       # verkko: vähintään toinen pää varma
    y=K.yhdista_laki(mn,mf,q.hog1_s,q.hog1_s+q.hog_hog_s,float(q.nopeus_hog1_m_s) if np.isfinite(q.nopeus_hog1_m_s) else R[r.h,'n']['vauhti'])
    A.append(dict(h=r.h,csv=r.csv,puoli=q.puoli,lahde=y['lahde'],N=-y['N'],Ns=y['N_sigma'],c=q.kierre,cs=q.kierre_sigma,cv=q.kierre_varma,comega=q.omega_deg_s,molemmat=bool(mn and mf and mn[3] and mf[3] and np.sign(mn[1])==np.sign(mf[1])),p=q.suunta_p,kauko=q.kauko_tila,torm=q.tormays_s))
A=pd.DataFrame(A); A.to_pickle('csv_kierrokset.pkl'); A=A[A.c.notna()]
def rivi(n,q): e=(q.c.abs()-q.N.abs()).abs(); print(f'{n:44s} n {len(q):3d}  suunta sama {np.mean(np.sign(q.c)==np.sign(q.N)):.0%} ({int((np.sign(q.c)!=np.sign(q.N)).sum())} eri)  määrä 25 % sisällä {np.mean(e<.25*q.N.abs()):.0%}  0,5 kierroksen sisällä {np.mean(e<.5):.0%}  ero med {e.median():.2f}  yli 1 kierros {np.mean(e>1):.0%}')
rivi('verkko: toinen pää varma',A); rivi('verkko: molemmat varmoja, sama suunta',A[A.molemmat]); rivi(' + koodi itse varma',A[A.cv==1]); rivi(' + koodi epävarma',A[A.cv!=1])
rata=A[(np.sign(A.c)==np.sign(A.comega))]; rivi('koodin suunta radasta, ei kahvasta',rata)
print('verkko keskim. kierroksia',A.N.abs().median().round(2),'koodi',A.c.abs().median().round(2)); print(A[A.molemmat&(np.sign(A.c)!=np.sign(A.N))].round(2).to_string())
