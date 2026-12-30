"""Kahvan kannen (keltainen / punainen) paikka leikkeestä: leikkeen keskitys kuvan mukaan, kun seurannan paikka on kohinainen (Turku)."""
import numpy as np,cv2
def maski(im,vari):
    h=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); H,S,V=h[...,0],h[...,1],h[...,2]
    return (((H>=17)&(H<=40)&(S>85)&(V>85)) if vari=='keltainen' else (((H<=8)|(H>=168))&(S>100)&(V>55))).astype(np.uint8)
def kannet(K,vari,koko=(33.,24.)):
    """(n,2): kannen paikka (sarake, rivi) tai nan. Rivi = kohta, jossa kannesta on ylhäältä laskien kertynyt vakioala (ei riipu siitä, leikkautuuko kannen alaosa pois leikkeestä)."""
    n=len(K); out=np.full((n,2),np.nan); c=(K.shape[1]-1)/2; A0=np.pi/4*koko[0]*koko[1]; Ay=.45*A0
    for i in range(n):
        m=cv2.morphologyEx(maski(K[i],vari),cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); k,L,st,ce=cv2.connectedComponentsWithStats(m)
        b=None
        for q in range(1,k):
            a=st[q,4]; w,h=st[q,2],st[q,3]
            if a<.45*A0 or w>1.8*koko[0]: continue
            d=np.hypot(ce[q,0]-c,(ce[q,1]-c-15)*.6); s=min(a/A0,1.5)-d/40
            if b is None or s>b[0]: b=(s,q)
        if b is None: continue
        r=(L==b[1]); cr=np.cumsum(r.sum(1)); j=int(np.searchsorted(cr,Ay)); y=j-(cr[j]-Ay)/max(r[j].sum(),1); xs=np.where(r[max(0,j-6):j+6].any(0))[0]; out[i]=((xs.min()+xs.max())/2,y)
    return out
def tasoita(t,x,ok,jaksot=2.0):
    """robusti tasoitus: paikallinen suora 0,6 s ikkunassa (Huber), aukot interpoloidaan."""
    y=np.empty(len(t)); T=t[ok]; Z=x[ok]
    if len(T)<4: return np.full(len(t),np.nan)
    for i,ti in enumerate(t):
        w=np.exp(-.5*((T-ti)/.3)**2)+1e-6; ww=w.copy()
        for _ in range(4):
            W=ww.sum(); m=(ww*(T-ti)).sum()/W; z=(ww*Z).sum()/W; sxx=(ww*(T-ti-m)**2).sum()/W+.02; b=(ww*(T-ti-m)*(Z-z)).sum()/W/sxx; a=z-b*m; r=Z-(a+b*(T-ti)); s=1.5*np.median(np.abs(r[w>.2])) if (w>.2).sum()>3 else 2.; ww=w/np.maximum(1,np.abs(r)/(1.5*s+.8))
        y[i]=a
    return y
def keskita(s,rivi=54.,sarake=39.5):
    """112 px -> 80 px niin, että kansi on kohdassa (sarake, rivi). Palauttaa (kuvat, onnistuneiden osuus)."""
    K=s['kuvat']; t=s['t']; P=kannet(K,s['vari']); ok=np.isfinite(P[:,0]); mx=-s['X']*1.75; my=s['Y']*1.75     # leikkeen keskipiste maassa (px, sarake/rivi-suunta)
    if ok.sum()<max(5,.15*len(t)): return None,ok.mean(),s['Y']
    c=(K.shape[1]-1)/2; gx=tasoita(t,mx+P[:,0]-c,ok); gy=tasoita(t,my+P[:,1]-c,ok); out=np.empty((len(K),80,80,3),np.uint8)
    for i in range(len(K)): px,py=gx[i]-mx[i]+c,gy[i]-my[i]+c; out[i]=cv2.warpAffine(K[i],np.float32([[1,0,sarake-px],[0,1,rivi-py]]),(80,80),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return out,ok.mean(),gy/1.75
