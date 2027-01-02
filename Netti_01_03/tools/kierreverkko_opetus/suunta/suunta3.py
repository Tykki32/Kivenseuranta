"""3. vaihe: testi 9 peliosalla, joita verkko tai uusi pää ei ole nähnyt."""
import sys,pickle; sys.argv=[sys.argv[0]]+sys.argv[1:]; import numpy as np,pandas as pd,json
import suunta2 as Z,merkinnat as M,laki; sys.path.insert(0,'/home/claude/kivenseuranta/Netti_01_03'); import kierreverkko as Kv
meta,t,Y,v,O=pickle.load(open('/tmp/lukittu7.pkl','rb')); D=M.Aineisto(meta,t,Y,v); G=list(dict.fromkeys(m['peli'] for m in meta)); p={k:O[k][0] for k in O}; L=Z.L; al,c=M.lukemat(p['i7']); A,R,pr,T,K,Sg,Ti,Nk=M.merkitse(D,G,p['i7'],p['cP'],L,None,p['i7']); F,Pb,T2=M.suunnat(D,G,A,L); S=np.concatenate([np.full(m['n'],i) for i,m in enumerate(meta)]); near=np.array([m['paa']=='n' for m in meta])[S]; tur=np.array([m['peli'].startswith('Turku') for m in meta])[S]; ix=np.concatenate([np.arange(Z.aa[i],Z.aa[i+1]) for i,m in enumerate(Z.M0) if m['peli'] in set(G)])
I=np.nonzero(Ti&(c>.7))[0]; W=dict(np.load('suunta_paa.npz')); z=np.concatenate([Z.z60(W,Z.piirteet(ix[I[a:a+4096]])) for a in range(0,len(I),4096)]); lo=Z.luku(z,F[I]); np.savez('/tmp/suunta3.npz',I=I,z=z,lo=lo)
for nm,q in(('heittopää Hyvinkää',near&~tur),('heittopää Turku',near&tur),('kaukopää Hyvinkää',~near&~tur),('kaukopää Turku',~near&tur)):
    w=q[I]&(Pb[I]>.97); u,inv=np.unique(S[I][w],return_inverse=True); n=np.bincount(inv); me=np.bincount(inv,lo[w])/n; k=n>=5; print('%-18s kuvista oikein %.1f %% (1. puolikas %.1f, 2. puolikas %.1f) | varmoja |lo|>2: %.0f %%, niistä oikein %.2f %% | heitoista %.1f %% (%d/%d)'%(nm,100*(lo[w]>0).mean(),100*(lo[w&(F[I]<180)]>0).mean(),100*(lo[w&(F[I]>=180)]>0).mean(),100*(abs(lo[w])>2).mean(),100*(lo[w&(abs(lo)>2)]>0).mean(),100*(me[k]>0).mean(),(me[k]>0).sum(),k.sum()),'väärin:',[(meta[x]['peli'][-8:],meta[x]['h'],round(y,1)) for x,y in zip(u[k&(me<0)],me[k&(me<0)])][:12])
for h in('219',): j=D.heitot[('02',h)]['f']; w=S[I]==j; print('02 h219 kaukopää: malli p %.3f, verkko'%D.suunta[j]['p'],lo[w].mean().round(1),'(negatiivinen = malli väärässä)')
# riippumaton koe: kummankin pään suunta vain verkolta, kiertymä ohjelman omasta laskusta (yhdista_laki) -> ero 360° jaksolla
Q=pd.read_pickle('../kierrosluku3.pkl'); Q=Q[~Q.ris].copy()
def taysi(i,th,tt):                                       # ohjelman kulma th (mod 180) hetkellä tt -> täysi kulma verkon suunnalla
    w=np.nonzero(S[I]==i)[0]
    if len(w)<5 or i not in D.kayra: return np.nan,0.
    y=D.vali(i); k=D.kayra[i]['th']; m=Z.luku(z[w],(k[I[w]-y.start])%360).mean(); f=float(np.interp(tt,D.t[y],k))+180*(m<0); return f+((th-f+90)%180-90),abs(m)
E=[]
for x in Q.itertuples():
    d=D.heitot[(x.peli,x.h)]; a,la=taysi(d['n'],x.thn,x.tn); b,lb=taysi(d['f'],x.thf,x.tf); E.append((M.w360(b-a-180-x.ennuste) if np.isfinite(a+b) else np.nan,min(la,lb)))
Q['ero'],Q['lo']=np.array(E,float).T; k=Q.ero.notna(); e=Q.ero[k]; print('\nkiertymän ero mallin ennusteeseen, koko kierros: heittoja',k.sum(),'| 30° lokerot',np.histogram(e,np.arange(-180,181,30))[0].tolist()); print('alle 45°: %.1f %%, alle 90°: %.1f %% | 90-135°: %.1f %%, yli 135°: %.1f %% | hajonta (MAD) %.1f°'%(100*(abs(e)<45).mean(),100*(abs(e)<90).mean(),100*((abs(e)>=90)&(abs(e)<135)).mean(),100*(abs(e)>=135).mean(),1.4826*np.median(abs(e-np.median(e)))))
v_=Q.lo>2; print('varmat (kummankin pään |lo|>2): %d, alle 90°: %.1f %%'%(v_.sum(),100*(abs(Q.ero[v_])<90).mean())); b_=Q[k&(abs(Q.ero)>90)]; print(b_.assign(kierr=b_.ennuste/360)[['peli','h','om_n','om_f','T','kierr','sig','ero','lo']].round(1).to_string()); Q.to_pickle('../kierrosluku360.pkl')
