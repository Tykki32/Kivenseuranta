"""Molemmat päät ohjelman nykyisellä koodilla, kun verkon lukemat on laskettu valmiiksi (/tmp/lukittu8.pkl). python3 kasi8.py"""
import sys,pickle; R_='/home/claude/kivenseuranta/Netti_01_03'; sys.path.insert(0,R_); import numpy as np,pandas as pd,kierreverkko as K,kulmaverkko as ku,kivi_netti as kv; from multiprocessing import Pool
kv.kivi_asetus=lambda cam,n,o=None:False; K.leike=lambda cam,X,Y,roi,cx,cy,koko=56:(np.array([roi]),0.); K.punaista=lambda k:1.; K.kivi_luku=lambda k:5.
meta,t,Y,v,O=pickle.load(open(sys.argv[1],'rb')); a=np.r_[0,np.cumsum([m['n'] for m in meta])]; S={}
def verk(m=False): return dict(P={'h/w':1} if S['kasi'] else {})
def enn(mallit,x,kierrot=None): i=np.asarray(S['x']); return O[S['w']][0][i].astype(float)
K.verkko=verk
def lukemat(x): return [int(k[0]) for k in x]
_a=np.array
def teht(q):
    i,w,ka,raja,om=q; m=meta[i]; z=np.arange(a[i],a[i+1]); S.update(w=w,kasi=ka); K.LUKU_RAJA=raja; kauko=m['paa']=='f'
    ku.ennusta=lambda mal,k,kierrot=None:O[w][0][np.asarray(IDX[0])].astype(float); ku.ennusta_kasi=lambda mal,k:(O[w][0][np.asarray(IDX[0])].astype(float),O[w][2][np.asarray(IDX[0])].astype(float))
    IDX=[None]; ta=m['ti'] if not kauko else t[z[0]]
    def np_array(k,*r,**s): return _a(k,*r,**s)
    hav=[(float(t[j]),int(j),0.,float(Y[j]),int(j),0,0) for j in z]
    L=[]
    def leike(cam,X,Yy,roi,cx,cy,koko=56): L.append(int(roi)); return roi,0.
    K.leike=leike; K.np=NP(IDX,L); r=K.arvioi(None,'punainen',hav,ta,kauko=kauko,omega_ennakko=om); return {k:r.get(k) for k in ('omega_deg_s','varma','t_keski','vauhti','omega_sd_deg_s','virhe','t_irti','jaannos_deg','ruutuja_puhdas','theta0_deg','omega_ml_deg_s','ikkuna_s')}
class NP:
    """np, jonka np.array(kuvat, np.uint8) palauttaa kuvien numerot muistiin (kuvia ei tarvita)"""
    def __init__(s,I,L): s.I=I
    def __getattr__(s,k): return getattr(np,k)
    def array(s,x,*r,**q):
        if r and r[0] is np.uint8: s.I[0]=[int(k) for k in x]; return np.zeros((len(x),1))
        return np.array(x,*r,**q)
if __name__=='__main__':
    Ix=[i for i,m in enumerate(meta) if m['kivi']]; V=dict(i7=('i7',False,.7)); R=[]
    with Pool(2) as P:
        for nm,(w,ka,ra) in V.items():
            N=[i for i in Ix if meta[i]['paa']=='n']; rn=P.map(teht,[(i,w,ka,ra,None) for i in N],chunksize=8); om={(meta[i]['peli'],str(meta[i]['h'])):(r['omega_deg_s'],r['t_keski'],r['omega_sd_deg_s']) for i,r in zip(N,rn) if r['virhe'] is None and r['varma']}
            F=[i for i in Ix if meta[i]['paa']=='f']; rf=P.map(teht,[(i,w,ka,ra,om.get((meta[i]['peli'],str(meta[i]['h'])))) for i in F],chunksize=8); R+=[dict(nm=nm,i=i,peli=meta[i]['peli'],h=str(meta[i]['h']),paa=meta[i]['paa'],**r) for i,r in zip(N+F,rn+rf)]; print(nm,'heittopää varmoja',sum(bool(r['varma']) for r in rn),'/',len(N),'kaukopää',sum(bool(r['varma']) for r in rf),'/',len(F),flush=True)
    pd.DataFrame(R).to_pickle(sys.argv[2])
