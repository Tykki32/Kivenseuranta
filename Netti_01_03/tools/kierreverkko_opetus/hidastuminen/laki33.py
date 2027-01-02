"""Sama yhteissovitus, kun kameroiden välinen aikaero (sekunteja, halleittain) saa vapaasti asettua: selittääkö se ristiriidan?"""
import numpy as np,pandas as pd,laki31 as J,laki20 as L,laki21 as Z,sys; from scipy.optimize import minimize
R=J.R; G=Z.G; A=np.ones(len(R),bool); I=np.nonzero(J.SF>=0)[0]; tur=R.peli.str.startswith('Turku').values; s=R.s.values
def e2e(nm,x,nu):
    """nu: ln tau, ln sp, ln sq, ln se, siirto Tur, siirto Hyv (astetta), aikaero Tur, Hyv (0,01 s)"""
    f=L.LAIT[nm][0]; a,b,c=L.ennuste(f,np.asarray(x),R,G,None); tau,sp,sq,se=np.exp(nu[:4]); sn2=R.sn.values**2+se**2; S00=b[0]**2*sn2+c[0]**2*tau**2+sp**2; S11=b[1]**2*sn2+c[1]**2*tau**2+R.sf.values**2+sq**2; S01=b[0]*b[1]*sn2+c[0]*c[1]*tau**2; e0=L.w360(R.phi.values-np.where(tur,nu[4],nu[5])*s-np.where(tur,nu[6],nu[7])*.01*a[0]/R['T'].values-a[0]); e1=R.of.values-a[1]; D=S00*S11-S01**2; q=(S11*e0**2-2*S01*e0*e1+S00*e1**2)/D; return np.log(.97*np.exp(-.5*q)/(2*np.pi*np.sqrt(D))+.03/360/60),e0,e1
def sov(nm,wk,aika=True):
    x0=np.r_[J.M[nm][1],J.NU,0.,0.]; n=len(J.M[nm][1]); m,_,ex=J.M[nm]
    def g(x):
        if abs(x).max()>40: return 1e9
        y=x.copy(); y[-2:]*=aika; return -e2e(nm,y[:n],y[n:])[0].sum()+.5*((x[n:n+4]-np.log([.13,8.,2.,.7]))**2/.5**2).sum()+.5*((x[n+4:]/10)**2).sum()+(wk*J.kauko(ex(x[:n]),m,I)[:,0].sum() if wk else 0)
    d=np.r_[.08*np.ones(n),.15,.3,.2,.3,2,2,3,3]; x=x0
    for _ in range(2): r=minimize(g,x,method='Nelder-Mead',options=dict(maxfev=450,xatol=.002,fatol=.2,adaptive=True,initial_simplex=x+np.r_[np.zeros((1,len(x))),np.diag(d)])); x=r.x
    y=x.copy(); y[-2:]*=aika; return y,n
if __name__=='__main__':
    b=-J.kauko(np.r_[np.log([.57,.0157]),1.],0,I)[:,0].sum()
    for nm,wk,ai in(('(A+Bw)/v',0,True),('(A+Bw)v^-q',0,False),('(A+Bw)v^-q',0,True),('(A+Bw)v^-q',1,False),('(A+Bw)v^-q',1,True),('(A+Bw)(v2+v02)^-q/2',0,True)):
        y,n=sov(nm,wk,ai); l,e0,e1=e2e(nm,y[:n],y[n:]); m,_,ex=J.M[nm]; k=-J.kauko(ex(y[:n]),m,I)[:,0].sum(); print('%-22s %-22s aikaero %s | vakiot %s | tau %.3f sp %.1f sq %.2f se %.2f siirto %.1f %.1f aikaero %.2f %.2f s | päästä päähän %.1f sarjat %+.1f'%(nm,'vain päästä päähän' if not wk else 'yhdessä','vapaa' if ai else '0',np.round(y[:n],3),*np.exp(y[n:n+4]),*y[n+4:n+6],*(y[n+6:n+8]*.01),l.sum(),k-b),flush=True)
