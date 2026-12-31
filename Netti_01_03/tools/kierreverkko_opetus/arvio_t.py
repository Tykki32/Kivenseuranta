"""Turun testi samoilla mittareilla: suunta tähtäykseen (koko peli), päiden sopu. python3 arvio_t.py w1,w2 [ikkuna]"""
import sys; sys.path.insert(0,'/home/claude/tyo'); import koe_alku as ka,koe_ikkuna as ki,numpy as np,pandas as pd,kierreverkko as K
from koe_ikkuna import C
def aim():
    O=pd.read_pickle('csv_vertailu.pkl'); O=O[O.dt.abs()<1.5]; c=pd.read_csv('palvelin/THeE.csv').set_index('heitto'); return {r.h:c.loc[r.csv].liuku_T_cm for r in O.itertuples() if abs(c.loc[r.csv].liuku_T_cm)>=40}
def rivi(w,peli='U',ikk=None,ta=None):
    O=ka.laske(w,peli); f=(lambda s:s['t_irr']) if ikk is None else (lambda s:max(s['t_irr'],s['t'][-1]-ikk)); t,A=ka.taulu(O,f); ta=ta or {}
    def suunta(q,varma):
        k=[h for (h,p),r in A.items() if p==q and h in ta and 'virhe' not in r and (not varma or r['varma'])]; return sum(np.sign(A[h,q]['omega_deg_s'])==np.sign(ta[h]) for h in k),len(k)
    a,b,c,d=suunta('n',0),suunta('n',1),suunta('f',0),suunta('f',1)
    t=t[t.vf]; s=np.sign(t.n)==np.sign(t.f); e=np.minimum(np.where(s,abs(K.kierre_myohemmin(t.n.values,t.iv.values)-abs(t.f.values)),60),60); y=np.where(s,e/abs(t.f),9)>.25; v=t.vn.values.astype(bool)
    print(f'{w:5s} ikkuna {ikk or "irr":>4}  suunta lähi {a[0]}/{a[1]} varmat {b[0]}/{b[1]} kauko varmat {d[0]}/{d[1]} | sopu n {len(t)} väärä {(~s).sum()} yli25 {y.mean():.0%} med {np.median(e):.1f} ka {e.mean():.1f} | molemmat varmat {v.sum()}: yli25 {y[v].mean():.0%} med {np.median(e[v]):.1f} ka {e[v].mean():.1f}',flush=True); return t.assign(e=e).set_index('h')
if __name__=='__main__':
    ta=aim()
    for w in sys.argv[1].split(','):
        for i in (None,1.2,.9): rivi(w,'U',i,ta)
