"""Onko kulmamittauksessa järjestelmällinen virhe (kulman, puolen, etäisyyden mukaan), joka vääristää kierrettä? Signeerattu ero d = vn - vf*exp(C*iv) selitetään kulmaharhan muutoksella ikkunan aikana. Ristiinvalidointi peleittäin."""
import numpy as np,pandas as pd,pickle
t=pd.read_pickle('budjetti.pkl'); t=t[t.kivi&t.hyva].copy(); C=pd.read_pickle('C_peleittain.pkl'); t['C']=t.p.map(C).fillna(.0246)
S={}; pu={}; 
for f in t.osa.unique():
    for s in pickle.load(open(f'S_{f}_gF.pkl','rb')): s.pop('K'); S[f,s['h'],s['paa']]=s
    d=pickle.load(open(f'keruu/{f}.pkl','rb'))
    for h,x in d['heitot'].items(): pu[f,h]=x['puoli']
    del d
t['puoli']=[pu[a,h] for a,h in zip(t.osa,t.h)]; pickle.dump(({k:{q:v[q] for q in('t','X','Y','kulma','omega','om_itse','ref','v','T','luot','res') if q in v} for k,v in S.items()},t),open('harha_data.pkl','wb'))
print(list(next(iter(S.values())).keys()))
def piir(s,om):   # kulmaharhan perusfunktiot: cos2k, sin2k, sin4k, cos4k ja aika -> kaltevuus sovituksessa
    tt=s['t']-s['t'].mean(); k=np.radians(s['kulma']); den=(tt**2).sum(); sl=lambda x:float((x*tt).sum()/den); return [sl(np.cos(2*k)),sl(np.sin(2*k)),sl(np.cos(4*k)),sl(np.sin(4*k)),sl(np.radians(s['Y']-s['Y'].mean()))]
F=np.array([piir(S[a,h,'n'],0) for a,h in zip(t.osa,t.h)]); ex=np.exp(t.C*t.iv).values; Ff=np.array([piir(S[a,h,'f'],0) for a,h in zip(t.osa,t.h)])*ex[:,None]
d=(t.vn-t.vf*ex).values; ok=(np.sign(t.vn)==np.sign(t.vf)).values&(abs(d)<40); print('n',ok.sum(),'|d| mediaani',np.median(abs(d[ok])).round(2))
X=[]
for p in ('vasen','oikea'):
    m=(t.puoli==p).values[:,None]; X+= [F*m,m*1.*np.ones((len(t),1))]
X=np.hstack(X); Xf=np.hstack([Ff[:,:4]*(t.puoli==p).values[:,None] for p in('vasen','oikea')])
def rob(X,y,l=1e-3):
    w=np.ones(len(y))
    for _ in range(30): A=X*w[:,None]; b=np.linalg.solve(A.T@X+l*np.eye(X.shape[1])*np.diag(A.T@X).mean(),A.T@y); e=abs(y-X@b); w=1/np.maximum(1,e/6)
    return b
g=t.p.values
for nm,Z in (('ei mitään',None),('lähi: kulma+etäisyys+vakio',X),('lähi+kauko',np.hstack([X,Xf]))):
    e=np.full(len(d),np.nan)
    for q in np.unique(g):
        a=(g!=q)&ok; b=(g==q)&ok; e[b]=d[b] if Z is None else d[b]-Z[b]@rob(Z[a],d[a])
    e=e[ok]; r=e/abs(t.vn.values[ok]); print('%-28s |d| med %.2f p80 %.2f p90 %.2f  yli 25 %% ja 5°/s %.3f'%(nm,*np.percentile(abs(e),[50,80,90]),((abs(r)>.25)&(abs(e)>5)).mean()))
b=rob(X[ok],d[ok]); print('kertoimet (asteina): vasen',b[:6].round(2),'oikea',b[6:].round(2))
