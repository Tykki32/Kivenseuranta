import pandas as pd,numpy as np,sopu,os,sys
C=.0246
def lue(f,k): t=pd.read_pickle(f); t['law']=t.law/k*C; return t
def rivit(T,kol=('kn','kf','vn','vf')):
    g=T[T.kn.notna()&T.kf.notna()&(T.torm>1.5)&T.vn.notna()]; return sopu.mitta(g.kn.values,g.kf.values,g.law.values),sopu.mitta(g.vn.values,g.vf.values,g.law.values)
UUS=['01','02','04','05','06','07','08','11','12','Ahrenberg']
A=[]; 
for n in UUS+['03','09','03_b','09_b','10_b','15_b']:
    f=f'sopu_{n}_gF.pkl'; t=lue(f,.0184 if n in('03','09') else .022); t['peli']=n; A.append(t); k,v=rivit(t); print('%-10s n %3d hajonta %.2f -> %.2f  yli25 %2.0f%% -> %2.0f%%  suunta %d -> %d'%(n,k['n'],k['rob_sd'],v['rob_sd'],100*k['yli_25pc'],100*v['yli_25pc'],k['suunta_eri'],v['suunta_eri']))
for nm,L in (('10 uutta',UUS),('kaikki näkemättömät',UUS+['03','09','03_b','09_b','10_b','15_b'])):
    k,v=rivit(pd.concat([t for t in A if t.peli.iloc[0] in L])); print(nm,k,v)
W={}
for w in ('gF','g4'): W[w]=pd.concat([pd.read_pickle(f'T_{n}_{w}.pkl').assign(peli=n) for n in ('01','02','03','05','06','08','09')]).set_index(['peli','h'])
ix=W['gF'].index.intersection(W['g4'].index); a,b=W['gF'].loc[ix],W['g4'].loc[ix]; ok=(a.kn.notna()&a.kf.notna()&(a.torm>1.5)).values
print('gF vs g4, 7 peliä:',int(ok.sum())); E={}
for w,t in (('koodi',a.assign(vn=a.kn,vf=a.kf)),('gF',a),('g4',b)): g=t[ok]; print(w,sopu.mitta(g.vn.values,g.vf.values,g.law.values)); e=(np.log(abs(g.vn/g.vf))-g.law).values.copy(); e[(g.vn*g.vf<=0).values]=1; E[w]=np.minimum(abs(e),1)
rng=np.random.default_rng(0); d=E['gF']-E['g4']; bo=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(3000)]; print('virhe gF',E['gF'].mean().round(4),'g4',E['g4'].mean().round(4),'ero',d.mean().round(4),np.percentile(bo,[5,95]).round(4))
