"""Kiertorata ruutujakaumista: theta(t)=th0+om*tau(t), tau = int exp(-int c/v^q dt) dt (hidastumislaki dw/dt = -c w / v^q). Fourier-menetelmä: nopea tiheä omega-ruudukko."""
import numpy as np
NB=60; KUL=np.arange(0,180,3.)
def nopeus(t,Y,vmin=.08):
    """Tasoitettu vauhti (m/s) paikasta: 2. (tai 3.) asteen polynomi robustisti; ei saa kasvaa tyontojen jalkeen."""
    x=t-t.mean(); n=min(3 if len(t)>60 else 2,len(t)-1); w=np.ones(len(t))
    for _ in range(4):
        p=np.polyfit(x,Y,n,w=w); r=Y-np.polyval(p,x); s=1.5*np.median(abs(r))+.3; w=1/np.maximum(1,abs(r)/(2*s))
    return np.clip(np.abs(np.polyval(np.polyder(p),x))/100,vmin,6)
def tau(t,v,c,q=1.,ref=None,kiintea=None):
    k=c/v**q if kiintea is None else np.full(len(t),kiintea); dt=np.diff(t); I=np.r_[0,np.cumsum((k[1:]+k[:-1])/2*dt)]; g=np.exp(-I)
    T=np.r_[0,np.cumsum((g[1:]+g[:-1])/2*dt)]; 
    if ref is None: ref=(t[0]+t[-1])/2
    gr=np.interp(ref,t,g); return (T-np.interp(ref,t,T))/gr     # om = omega hetkella ref, th0 = kulma hetkella ref
def pen(p,lam=.5,kat=6.):
    l=-np.log(np.clip(p,1e-6,None)); return np.minimum((l-l.min(1,keepdims=True))*lam,kat)
def pinta(P,ta,om,paino=None):
    """J[om, th0] = sum_i pen_i(th0+om*ta_i)."""
    F=np.fft.rfft(P if paino is None else P*paino[:,None],axis=1); m=np.arange(F.shape[1]); J=np.zeros((len(om),F.shape[1]),complex)
    for a in range(0,len(om),256):
        ph=np.exp(2j*np.pi*m[None,None,:]*(om[a:a+256,None,None]*ta[None,:,None]/180.)); J[a:a+256]=(ph*F[None]).sum(1)
    return np.fft.irfft(J,NB,axis=1)
def ennakko(om,med=65.,sl=.8): a=np.maximum(np.abs(om),1.); return .5*(np.log(a/med)/sl)**2+np.log(a)
def sovita(p,t,ta,ohita=None,om_max=420.,med=65.,lam=.5):
    P=pen(p,lam); 
    if ohita is not None: P=np.where(ohita[:,None],0,P)
    T=max(t[-1]-t[0],.3); d=max(min(3.,4/T),.25); om=np.arange(-om_max,om_max+d,d); J=pinta(P,ta,om)+ennakko(om,med)[:,None]
    W=np.exp(-(J-J.min())); W/=W.sum(); po=W.sum(1); pc=po[om>0].sum(); s=1 if pc>=.5 else -1; m=om*s>0; q=po[m]/po[m].sum(); mu=(q*om[m]).sum(); sd=np.sqrt((q*(om[m]-mu)**2).sum())
    i,j=np.unravel_index(np.argmin(J),J.shape); r=(KUL[np.argmax(p,1)]-(KUL[j]+om[i]*ta)+90)%180-90
    return dict(omega=mu,sd=sd,om_ml=om[i],th0=KUL[j],p=max(pc,1-pc),J=J.min(),res=r,kesk=float(q[np.abs(om[m]-om[i])<=max(3*sd if sd<5 else 5,3)].sum()))
