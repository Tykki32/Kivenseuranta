import sys; sys.path.insert(0,'/home/claude/tyo'); import vertaa_painot as vp,pickle,numpy as np,pandas as pd,kierreverkko as K,vertaa_uusi as v
w=sys.argv[1]; c=pd.read_csv('palvelin/THeE.csv'); R=vp.aja(vp.sarjat(),w); X=pd.read_pickle('vaarat.pkl'); W=set(X[X.vaara].h); H={k:h for k,h,_,s in v.lataa() if h}
print('palvelimen heittoja',len(c),'kierre annettu',c.kierre.notna().sum(),'varma',int(c.kierre_varma.fillna(0).sum()),'kaukokierre',c.omega_kauko_deg_s.notna().sum(),'lähde',c.kierre_lahde.value_counts().to_dict())
O=[]
for k,h in H.items():
    if not h['hog1_f']: continue
    q=c[(c.vari==h['vari'])&(abs(c.hog1_s-h['hog1_f']/30)<4)]
    if not len(q): continue
    r=q.iloc[(q.hog1_s-h['hog1_f']/30).abs().argmin()]; n=R.get((k,'n')); f=R.get((k,'f')); g=lambda a:a if a and 'virhe' not in a else {}
    O.append(dict(h=k,csv=int(r.heitto),dt=r.hog1_s-h['hog1_f']/30,hh=r.hog_hog_s,c_kierre=r.kierre,c_varma=r.kierre_varma,c_n=r.omega_deg_s,c_f=r.omega_kauko_deg_s,n=g(n).get('omega_deg_s'),nv=g(n).get('varma'),f=g(f).get('omega_deg_s') if k not in W else None,fv=g(f).get('varma') if k not in W else None,vn=g(n).get('vauhti'),tn=g(n).get('t_keski'),hog1=h['hog1_f']/30))
O=pd.DataFrame(O); O.to_pickle('csv_vertailu.pkl'); print('yhdistetty',len(O),'aikaero hog1 mediaani',round(O.dt.median(),2))
a=O[O.nv==True]; print('verkko varma lähipäässä',len(a),': palvelimen lähikierre eri suunta',(np.sign(a.c_n)!=np.sign(a.n))[a.c_n.notna()].mean().round(2),' ero med',(abs(a.c_n)-abs(a.n)).abs().median().round(1),' suunta+suuruus 25 %',((a.c_n-a.n).abs()<.25*a.n.abs())[a.c_n.notna()].mean().round(2),'n',a.c_n.notna().sum())
b=a[a.c_kierre.notna()]; print('kierrosmäärän suunta eri',(np.sign(b.c_kierre)!=np.sign(b.n)).mean().round(2),'n',len(b)); s=a[(a.fv==True)&(np.sign(a.n.astype(float))==np.sign(a.f.astype(float)))]; print('molemmat päät varmoja ja samaa mieltä',len(s),'palvelimen kierrosmäärän suunta eri',(np.sign(s.c_kierre)!=np.sign(s.n))[s.c_kierre.notna()].mean().round(2),s.c_kierre.notna().sum())
print(O.round(1).head(45).to_string())
