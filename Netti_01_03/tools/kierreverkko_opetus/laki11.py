"""Muita muotoja: potenssi dω/dt=-K ω^q / v^p ja (A/v^r + Bω/v^p). Peli kerrallaan sivussa, yhteiset parametrit."""
import numpy as np,pandas as pd,sys
from scipy.optimize import minimize
A=pd.read_pickle('laki10.pkl'); gp=A.peli.values
a0=((A.v1-A.v2)/A.dt).values
def I(p,g): x=1-p; k=((g.v1-g.v2)/g.dt).values; return np.log(g.v1.values/g.v2.values)/k if abs(x)<1e-3 else (g.v1.values**x-g.v2.values**x)/(x*k)
def Fpot(b,g,K,q,p): b=np.maximum(b,.3); x=1-q; return (b**x+x*K*I(p,g))**(1/x) if abs(x)>1e-3 else b*np.exp(K*I(p,g))
def Fab(b,g,AA,B,r,p):
    b=np.maximum(b,0); n=24; v=g.v2.values; dt=g.dt.values/n; k=((g.v1-g.v2)/g.dt).values; w=b.copy()
    for i in range(n): vm=v+k*dt*.5; w=(w+AA*vm**-r/(B*vm**-p)*(1-np.exp(-B*vm**-p*dt))*1)*np.exp(B*vm**-p*dt) if False else w*np.exp(B*vm**-p*dt)+AA*vm**-r*(np.exp(B*vm**-p*dt)-1)/(B*vm**-p); v=v+k*dt
    return w
M={'pot q,p':(lambda b,g,t:Fpot(b,g,np.exp(t[0]),t[1],t[2]),[-2.,.5,1.]),'pot q, p=1':(lambda b,g,t:Fpot(b,g,np.exp(t[0]),t[1],1.),[-2.,.5]),'A/v+Bw/v':(lambda b,g,t:Fab(b,g,np.exp(t[0]),np.exp(t[1]),1,1),[-.1,-4.6]),'A/v^r+Bw/v':(lambda b,g,t:Fab(b,g,np.exp(t[0]),np.exp(t[1]),t[2],1),[-.1,-4.6,1.]),'(A+Bw)/v^p':(lambda b,g,t:Fab(b,g,np.exp(t[0]),np.exp(t[1]),t[2],t[2]),[-.1,-4.6,1.]),'A/v^r+Bw':(lambda b,g,t:Fab(b,g,np.exp(t[0]),np.exp(t[1]),t[2],0),[-.1,-4.6,1.5])}
def nll(F,t,g,th):
    b=g.b.values; f=F(b,g,t); f1=F(np.maximum(b,0)+1,g,t); d=g.a.values-f; s=np.sqrt(th[0]**2+(th[1]*(f1-f))**2+(th[2]*(f-np.maximum(b,0)))**2); return np.log(s)+2.5*np.log1p((d/s)**2/4),d,f
for nm,(F,t0) in M.items():
    o=lambda x,g:np.nan_to_num(nll(F,x[3:],g,np.exp(x[:3]))[0],nan=20).sum(); x0=np.r_[np.log([3.5,1.5,.22]),t0]; fu=minimize(o,x0,args=(A,),method='Nelder-Mead',options=dict(maxiter=900,xatol=1e-3,fatol=.05)).x
    l=np.zeros(len(A)); d=l.copy(); f=l.copy()
    for p in np.unique(gp):
        b=gp==p; x=minimize(o,fu,args=(A[~b],),method='Nelder-Mead',options=dict(maxiter=150,xatol=2e-3,fatol=.1)).x; l[b],d[b],f[b]=nll(F,x[3:],A[b],np.exp(x[:3]))
    e=np.log(A.a/np.maximum(f,.5)); print('%-12s logl %.4f |d| med %.2f p80 %.2f p90 %.2f yli25 %.1f %% | sd:t %s par %s'%(nm,l.mean(),*np.percentile(abs(d),[50,80,90]),100*((abs(e)>.25)|(A.b<0)).mean(),np.exp(fu[:3]).round(2),np.r_[fu[3:]].round(3)),flush=True)
    c=pd.cut(f,[0,25,35,45,60,80,110,400]); print('    ennusteen mukaan: ',pd.Series(d).groupby(c,observed=True).median().round(1).tolist(),' mitatun mukaan:',pd.Series(d).groupby(pd.cut(A.a.values,[0,25,35,45,60,80,110,400]),observed=True).median().round(1).tolist())
