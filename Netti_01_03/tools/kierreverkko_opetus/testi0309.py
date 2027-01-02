"""Samat heitot, eri painot: python3 testi0309.py pelit painot"""
import sys,os,pickle,numpy as np,pandas as pd,pseudo as ps,sopu,arvio_yt as ay
pelit,w_=sys.argv[1].split(','),sys.argv[2].split(','); T={w:[] for w in w_}
for n in pelit:
    for w in w_:
        f=f'T_{n}_{w}.pkl'
        if not os.path.exists(f):
            S=ps.kasittele(dict(np.load(w+'.npz')),[n]); [s.update(hyva=ps.hyva(s)) for s in S]; t=sopu.taulu(S,ay.YT.get(n,ay.YT.get(n.split('_')[0])),c=.0246); t['peli']=n; t.to_pickle(f)
        t=pd.read_pickle(f); T[w].append(t.set_index(['peli','h']))
T={w:pd.concat(x) for w,x in T.items()}; ix=sorted(set.intersection(*[set(t.index) for t in T.values()])); a=T[w_[0]].loc[ix]; ok=(a.kn.notna()&a.kf.notna()&(a.torm>1.5)).values; g=a[ok]
print(pelit,'n',len(g)); print('koodi',sopu.mitta(g.kn.values,g.kf.values,g.law.values)); E={}
for w,t in T.items(): g=t.loc[ix][ok]; print(w,sopu.mitta(g.vn.values,g.vf.values,g.law.values),'hyvaksytty',int(g.hyva.sum()),'med',g.med_n.median().round(2),g.med_f.median().round(2)); e=np.log(abs(g.vn/g.vf))-g.law; e[(g.vn*g.vf<=0)]=1.; E[w]=np.minimum(abs(e),1).values
if len(w_)>1:
    rng=np.random.default_rng(0); d=E[w_[0]]-E[w_[-1]]; b=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(2000)]; print(f'virhe {w_[0]} - {w_[-1]}: {d.mean():.4f}, 90 %: {np.percentile(b,5):.4f} .. {np.percentile(b,95):.4f}')
