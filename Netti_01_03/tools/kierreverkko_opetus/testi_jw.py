"""Turun riippumaton testipeli jwE8 (treenipeli 7.12.2026, 1080p). Tähtäys heittopään radasta (suora X(Y) ennen irrotusta ja sen jälkeen, jatkettuna kaukopään T-viivalle)."""
import sys; sys.path[:0]=['/home/claude/tyo']; import arvio_t as at,koe_alku as ka,koe_ikkuna as ki,mittaa as m,numpy as np
def tahtays(S,raja=60):
    ta={}
    for (h,q),s in S.items():
        if q!='n': continue
        o=np.asarray(s['ulk'])<.3; X,Y=np.asarray(s['X'])[o],np.asarray(s['Y'])[o]
        if len(X)<25 or np.ptp(Y)<250: continue
        w=np.ones(len(X))
        for _ in range(6): p=np.polyfit(Y,X,1,w=w); r=X-np.polyval(p,Y); w=1/np.maximum(1,abs(r)/(2*(1.5*np.median(abs(r))+.2)))
        x=np.polyval(p,3474.72)
        if abs(x)>=raja: ta[h]=x
    return ta
if __name__=='__main__':
    a=at.aim(); b=tahtays(ki.sarjat('U'),40); k=[h for h in a if h in b]; print('tarkistus THeE: oma tähtäys samaa mieltä ohjelman kanssa',sum(np.sign(a[h])==np.sign(b[h]) for h in k),'/',len(k))
    ta=tahtays(ki.sarjat('Turku_jwE8')); print('jwE8 tähtäys',len(ta))
    for w in sys.argv[1].split(','): at.rivi(w,'Turku_jwE8',None,ta)
