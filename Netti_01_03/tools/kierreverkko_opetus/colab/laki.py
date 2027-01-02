"""Kierteen hidastumismalli: yhdistää heittopään ja kaukopään kierteet. Saa käyttöönsä nopeudet ja ajat; verkko ei saa niitä koskaan.
    d omega / dt = -C (omega/70)^p v^-q         omega °/s, v m/s, kiven rata dv/dt = -c v^-0,25"""
import numpy as np,numba as nb
SK=2.; TIH=6.
@nb.njit(cache=True)
def f_(w,v,C,p,q): return C*(w/70.)**p*v**-q if w>0 else 0.
@nb.njit(cache=True)
def rata(t,v,i0,om,C,p,q,out):
    """kiertymä (astetta) hetkinä t, kun kierre hetkellä t[i0] on om"""
    n=len(t); H=2; out[i0]=0.
    for su in (1,-1):
        w=om; th=0.; i=i0
        while 0<=i+su<n:
            h=(t[i+su]-t[i])/H; dv=(v[i+su]-v[i])/H
            for z in range(H):
                fa=f_(w,v[i]+dv*z,C,p,q); w2=max(w-h*fa,0.); wn=max(w-h*(fa+f_(w2,v[i]+dv*(z+1),C,p,q))/2,0.); th+=h*(w+wn)/2; w=wn
            i+=su; out[i]=th
@nb.njit(cache=True)
def pyora(t,v,al,paino,i0,om0,sg,C,p,q):
    """Yhden sarjan kiertorata kulmalukemista. Palauttaa kustannus, om, theta0, varianssi, mediaanijäännös, osuus alle 12 asteen"""
    n=len(t); A=np.empty(n); B=np.empty(n); best=1e18;bo=om0;bs=1.;bt=0.;om=om0;th0=0.; rr=np.empty(n); br=np.empty(n)
    for it in range(8):
        rata(t,v,i0,om,C,p,q,A); rata(t,v,i0,om+.5,C,p,q,B)
        if it==0:
            x=0.;y=0.
            for i in range(n): d=np.radians(2*(al[i]-sg*A[i])); x+=paino[i]*np.cos(d); y+=paino[i]*np.sin(d)
            th0=np.degrees(np.arctan2(y,x))/2
        S00=1e-9;S01=0.;S11=1e-9;b0=0.;b1=0.;L=0.
        for i in range(n):
            e=(al[i]-sg*A[i]-th0+90)%180-90; rr[i]=abs(e); J=sg*(B[i]-A[i])/.5; w=paino[i]/(1+(e/SK)**2/3); L+=paino[i]*2*np.log(1+(e/SK)**2/3); S00+=w;S01+=w*J;S11+=w*J*J;b0+=w*e;b1+=w*e*J
        D=S00*S11-S01*S01
        if L<best: best=L;bo=om;bs=S00/D;bt=th0;br[:]=rr
        th0+=(S11*b0-S01*b1)/D; om=min(max(om+(S00*b1-S01*b0)/D,1.),720.)
    return best,bo,bt,bs*SK*SK*TIH,np.median(br),np.mean(br<12.)
@nb.njit(cache=True)
def valilla(om,v1,v2,T,C,p,q,N=20):
    """kierre kaukopäässä heittopään kierteestä (v1 -> v2 ajassa T)"""
    w=om; h=T/N; a=v1**1.25; b=v2**1.25
    for j in range(N):
        fa=f_(w,(a+(b-a)*j/N)**.8,C,p,q); w2=max(w-h*fa,0.); w=max(w-h*(fa+f_(w2,(a+(b-a)*(j+1)/N)**.8,C,p,q))/2,0.)
    return w
@nb.njit(cache=True)
def takaisin(om,v1,v2,T,C,p,q,N=20):
    """kierre heittopäässä kaukopään kierteestä (sama malli taaksepäin)"""
    w=om; h=T/N; a=v1**1.25; b=v2**1.25
    for j in range(N,0,-1):
        fa=f_(w,(a+(b-a)*j/N)**.8,C,p,q); w=w+h*(fa+f_(w+h*fa,(a+(b-a)*(j-1)/N)**.8,C,p,q))/2
    return w
@nb.njit(cache=True,parallel=True)
def kaikki(I,t,v,al,pa,H,C,p,q,out):
    """H: i0_n, om_n, sg, i0_f, om_f, v1, v2, T. out: kust_n, kust_f, om_n, om_f, var_n, var_f, ennuste kaukopäähän"""
    for h in nb.prange(len(I)):
        a,b,e=I[h]; r=pyora(t[a:b],v[a:b],al[a:b],pa[a:b],int(H[h,0]),H[h,1],H[h,2],C,p,q); s=pyora(t[b:e],v[b:e],al[b:e],pa[b:e],int(H[h,3]),H[h,4],H[h,2],C,p,q)
        out[h,0]=r[0];out[h,1]=s[0];out[h,2]=r[1];out[h,3]=s[1];out[h,4]=r[3];out[h,5]=s[3];out[h,6]=valilla(r[1],H[h,5],H[h,6],H[h,7],C,p,q)
def tavoite(o,lisa=22.):
    """-log-uskottavuus: kulmat molemmissa päissä + päiden välinen kierre; lisa = lukuharhan varianssi (°/s)^2, 5 % harhalukemia"""
    g=np.clip(o[:,6]/np.maximum(o[:,2],1),.2,1); s=g*g*o[:,4]+o[:,5]+lisa+(.15*(o[:,2]-o[:,6]))**2; e=o[:,6]-o[:,3]; return -np.log(.95*np.exp(-e*e/2/s)/np.sqrt(2*np.pi*s)+.05/80)+(o[:,0]+o[:,1])/TIH
ALKU=np.array([np.log(1.508),.578,.764])
def sovita(I,t,v,al,pa,H,x0=None,askelia=70,ennakko=(.1,.12,.12)):
    """Hidastumismallin vakiot uudelleen nykyisen verkon lukemista. Vakiot ovat samat kaikille jäille; loiva ennakko pitää ne järkevinä."""
    from scipy.optimize import minimize
    o=np.empty((len(I),7)); x0=ALKU if x0 is None else np.asarray(x0,float)
    def f(x):
        if not(-2<x[0]<2 and 0<=x[1]<=1.5 and 0<=x[2]<=1.6): return 1e9
        kaikki(I,t,v,al,pa,H,np.exp(x[0]),x[1],x[2],o); return tavoite(o).sum()+.5*(((x-ALKU)/np.array(ennakko))**2).sum()
    r=minimize(f,x0,method='Nelder-Mead',options=dict(maxfev=askelia,xatol=.004,fatol=.3,initial_simplex=x0+np.array([[0,0,0],[.05,0,0],[0,.06,0],[0,0,.06]]))); f(r.x); return r.x,r.fun,o.copy()
