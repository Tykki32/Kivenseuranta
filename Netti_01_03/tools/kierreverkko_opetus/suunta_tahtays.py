import sys; sys.path.insert(0,'/home/claude/tyo'); import vertaa_painot as vp,numpy as np,pandas as pd,pickle
c=pd.read_csv('palvelin/THeE.csv').set_index('heitto'); S=vp.sarjat(); X=pd.read_pickle('vaarat.pkl'); W=set(X[X.vaara].h); O=pd.read_pickle('csv_vertailu.pkl'); O=O[O.dt.abs()<1.5]
g=lambda a:a if a and 'virhe' not in a else {}
Q=[]
for w in sys.argv[1].split(','):
    R=vp.aja(S,w)
    for r in O.itertuples():
        q=c.loc[r.csv]; n,f=g(R.get((r.h,'n'))),g(R.get((r.h,'f'))) if r.h not in W else {}
        kn=g(S[r.h,'n']['koodi']) if (r.h,'n') in S else {}; kf=g(S[r.h,'f']['koodi']) if (r.h,'f') in S and r.h not in W else {}
        Q.append(dict(w=w,h=r.h,tahtays=q.liuku_T_cm,cN=q.kierre,cn=q.omega_deg_s,cf=q.omega_kauko_deg_s,n=n.get('omega_deg_s'),nv=n.get('varma'),f=f.get('omega_deg_s'),fv=f.get('varma')))
Q=pd.DataFrame(Q); Q.to_pickle('tahtays.pkl')
for raja in (40,80):
    print('tähtäys vähintään',raja,'cm sivuun')
    for w,q in Q.groupby('w',sort=False):
        q=q[q.tahtays.abs()>=raja]; T=np.sign(q.tahtays)
        def r(nimi,x,m=None):
            k=x.notna()&(True if m is None else m); print(f'  {w} {nimi:34s} {int((np.sign(x[k].astype(float))==T[k]).sum())}/{int(k.sum())} = {(np.sign(x[k].astype(float))==T[k]).mean():.0%}')
        r('verkko lähi, kaikki',q.n); r('verkko lähi, varma',q.n,q.nv==True); r('verkko kauko, varma',q.f,q.fv==True); r('koodi kahvasta lähi',q.cn); r('koodi kahvasta kauko',q.cf)
