import sys; sys.path.insert(0,'/home/claude/tyo'); sys.path.insert(0,'/home/claude/kivenseuranta/Netti_01_03'); import numpy as np,cv2,pandas as pd,vertaa_uusi as v,kierreverkko as K,tilasto_uusi as T
O=v.lataa(); S={}
for k,_,q,s in O:
    if s is not None and ((k,q) not in S or len(s['t'])>len(S[k,q]['t'])): S[k,q]=s
W={59,159,183,211,217,221,226,300,334,393,400,407,415,430,435,100008,100018,100023,100036,100092,100118,100125,100185,100289,100309}
F=sorted(k for k,q in S if q=='f'); i=F.index(93)+1; print('tunnistamaton numero',F[i],S[F[i],'f']['vari']); W.add(F[i])
def piirre(s):
    P=K.kannet(list(s['kuvat']),s['vari']); ok=np.isfinite(P[:,0]); c=(s['kuvat'].shape[1]-1)/2; d=np.hypot(P[ok,0]-c,P[ok,1]-c-10) if ok.any() else np.array([99.])
    # kannen värin osuus tiukalla kylläisyydellä + rungon harmaa kannen alla
    m=[]; 
    for im in s['kuvat'][::max(1,len(s['kuvat'])//30)]:
        h=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); n=im.shape[0]//2; z=h[n-5:n+35,n-20:n+20]; H,Sa,V=z[...,0],z[...,1],z[...,2]; y=((H>=20)&(H<=36)&(Sa>140)&(V>120)) if s['vari']=='keltainen' else (((H<=6)|(H>=170))&(Sa>130)&(V>90)); m.append(y.mean())
    return ok.mean(),np.median(d),np.percentile(m,75)
X=pd.DataFrame([(k,k in W,S[k,'f']['vari'],*piirre(S[k,'f']),bool(S[k,'f']['verkko'].get('varma')),len(S[k,'f']['t'])) for k in F],columns='h vaara vari kansi etais tayt varma n'.split())
print('vääriä',X.vaara.sum(),'/',len(X),'| verkko merkitsi varmaksi: väärät',X[X.vaara].varma.sum(),'oikeat',X[~X.vaara].varma.sum(),'/',(~X.vaara).sum())
for c in('kansi','etais','tayt'): print(c,'väärät',np.percentile(X[X.vaara][c],[0,50,90,100]).round(2),'oikeat',np.percentile(X[~X.vaara][c],[0,5,10,50]).round(2))
print(X[X.vaara].sort_values('tayt').tail(5).to_string()); print(X[~X.vaara].sort_values('tayt').head(6).to_string()); X.to_pickle('vaarat.pkl')
R=pd.read_pickle('uusi_tulos.pkl'); g=R[R.koodi_n.notna()&R.verkko_n.notna()&~R.h.isin(W)]; T.til(g.koodi_n.values,g.koodi_f.values,g.koodi_iv.values,'koodi, oikeat kivet'); T.til(g.verkko_n.values,g.verkko_f.values,g.verkko_iv.values,'verkko, oikeat kivet'); q=g[g.verkko_ok]; T.til(q.verkko_n.values,q.verkko_f.values,q.verkko_iv.values,'verkko, varmat'); T.til(q.koodi_n.values,q.koodi_f.values,q.koodi_iv.values,'koodi, samat')
b=g[np.sign(g.verkko_n)!=np.sign(g.verkko_f)]; print(b[['h','vari','koodi_n','koodi_f','verkko_n','verkko_f','verkko_odotus','verkko_ok']].round(0).to_string())
