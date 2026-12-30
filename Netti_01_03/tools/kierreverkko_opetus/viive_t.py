"""Puoliskojen välinen aikaero heitoista: hog-hog-aika T vs. vauhdeista laskettu 2*21,945/(v1+v2). Vasen->oikea: T = tosi + d, oikea->vasen: T = tosi - d, joten d = (ero_v - ero_o)/2."""
import numpy as np,pandas as pd,pickle,os,arvio_yt as ay
from valmis import data
d=data(); R=[]
YT={**ay.YT,'Turku_N6':'N6_-KcwwhIg'}; YT={k:v for k,v in YT.items() if not k.endswith('_b')}
for n,yt in YT.items():
    q=d[d.yt==yt].copy()
    for c in ('nopeus_hog1_m_s','nopeus_hog2_m_s','hog_hog_s','hog1_s'): q[c]=pd.to_numeric(q[c],errors='coerce')
    pc=[c for c in q if 'puoli' in c or 'suunta' in c or 'paa' in c.lower()]
    if n=='01': print(pc,q[pc].head(2).to_string())
    H={}
    for f in (n,n+'_b'):
        if os.path.exists(f'keruu/{f}.pkl'): D=pickle.load(open(f'keruu/{f}.pkl','rb')); H.update({(h['hog1_f'] or -9e9)/D['fps']:h['puoli'] for h in D['heitot'].values()}); del D
    k=np.array(list(H)); q['pu']=[H[k[abs(k-x).argmin()]] if len(k) and np.isfinite(x) and abs(k-x).min()<1 else None for x in q.hog1_s]
    q=q[q.pu.notna()&q.hog_hog_s.notna()&(q.nopeus_hog2_m_s>.3)]; q['ero']=q.hog_hog_s-2*21.945/(q.nopeus_hog1_m_s+q.nopeus_hog2_m_s); q=q[abs(q.ero)<8]
    a,b=[q[q.pu==p].ero for p in('vasen','oikea')]; se=lambda x:1.25*1.4826*np.median(abs(x-x.median()))/np.sqrt(len(x)); R.append((n,len(a),a.median(),len(b),b.median(),(a.median()-b.median())/2,np.hypot(se(a),se(b))/2))
print(pd.DataFrame(R,columns='peli n_v ero_v n_o ero_o viive_s keskivirhe'.split()).round(2).to_string())
