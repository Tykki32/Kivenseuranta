import sys; sys.path.insert(0,'/home/claude/tyo'); import vertaa_painot as vp,numpy as np,pandas as pd,kierreverkko as K,tilasto_uusi as T
S=vp.sarjat(); X=pd.read_pickle('vaarat.pkl'); W=set(X[X.vaara].h); O=pd.read_pickle('csv_vertailu.pkl'); O=O[O.dt.abs()<1.5]; c=pd.read_csv('palvelin/THeE.csv').set_index('heitto'); ta={r.h:c.loc[r.csv].liuku_T_cm for r in O.itertuples()}
D={}
for w in sys.argv[1].split(','):
    R=vp.aja(S,w); t=vp.taulu(S,R,W); t=t[t.h>=100000].set_index('h'); D[w]=t; same=np.sign(t.n)==np.sign(t.f); e=np.where(same,abs(K.kierre_myohemmin(t.n.values,t.iv.values)-abs(t.f.values)),60); rel=np.where(same,e/abs(t.f.values),9); ok=t.ok.values
    vn=[k for (k,q),r in R.items() if q=='n' and k>=100000 and 'virhe' not in r]; vk=[k for k in vn if R[k,'n'].get('varma')]; sg=lambda L,q:(sum(np.sign(R[k,q]['omega_deg_s'])==np.sign(ta[k]) for k in L if k in ta and abs(ta[k])>=40),sum(k in ta and abs(ta[k])>=40 for k in L)); fk=[k for (k,q),r in R.items() if q=='f' and k>=100000 and k not in W and r.get('varma')]
    print(f'{w}: n {len(t)}, suunta eri {(~same).sum()}, yli 25 % {np.mean(rel>.25):.0%}, ero med {np.median(e):.1f} | varmat {ok.sum()}: yli 25 % {np.mean(rel[ok]>.25):.0%}, med {np.median(e[ok]):.1f} | lähi varmoja {len(vk)}/{len(vn)}, tähtäys lähi kaikki {sg(vn,"n")}, varmat {sg(vk,"n")}, kauko {sg(fk,"f")}'); D[w]=t.assign(e=np.minimum(e,60))
ws=list(D); rng=np.random.default_rng(1)
for w in ws[1:]:
    ix=D[ws[0]].index.intersection(D[w].index); d=(D[ws[0]].e[ix]-D[w].e[ix]).values; b=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(3000)]; print(f'{ws[0]} - {w}: {d.mean():+.1f} °/s (90 %: {np.percentile(b,5):+.1f}..{np.percentile(b,95):+.1f}), n {len(d)}')
