"""Hidastumislaki oikealla virhemallilla: tosi alkukierre w0 ~ lognormaali (sovitetaan), n = w0 + e_n (sd ilmoitettu * kn), f = laki(w0, k) + e_f, k ~ N(1, tau); 3 % poikkeavia. w0 integroidaan pois, joten suunta (lähi->kauko / kauko->lähi) ei vaikuta."""
import numpy as np,pandas as pd,sys
from scipy.optimize import minimize
t=pd.read_pickle('parit2_gF.pkl'); g=t[(t.torm.fillna(99)>1.5)&t.ok&~t.hyl&(np.sign(t.n)==np.sign(t.f))].copy(); n,f,sn,sf,iv,dt=(g[c].values.astype(float) for c in('n','f','sn','sf','iv','dt')); n,f=abs(n),abs(f); W=np.exp(np.linspace(np.log(6),np.log(320),260)); lw=np.log(W); dw=np.gradient(W)
def logl(x,m,tyyppi):
    kn,tau,mu,sg=np.exp(x[0]),np.exp(x[1]),x[2],np.exp(x[3]); A,B={'AB':lambda:(np.exp(x[4]),np.exp(x[5])),'B':lambda:(1e-6,np.exp(x[4])),'A':lambda:(np.exp(x[4]),1e-5),'dt':lambda:(1e-6,np.exp(x[4]))}[tyyppi](); I=(dt if tyyppi=='dt' else iv)[m][:,None]; r=A/B
    F=np.maximum((W[None]+r)*np.exp(-B*I)-r,0); dF=(W[None]-F)*tau; s2=np.sqrt(sf[m][:,None]**2+dF**2); s1=sn[m][:,None]*kn
    pr=np.exp(-.5*((lw-mu)/sg)**2)/sg/W/2.5066*dw; a=np.exp(-.5*((n[m][:,None]-W[None])/s1)**2)/s1; b=np.exp(-.5*((f[m][:,None]-F)/s2)**2)/s2/2.5066; s3=25.; bo=np.exp(-.5*((f[m][:,None]-F)/s3)**2)/s3/2.5066
    return np.log(((.97*b+.03*bo)*a*pr).sum(1)/2.5066+1e-300)
S0={'AB':[.15,-1.4,4.1,-.7,-.7,-4.4],'B':[.15,-1.4,4.1,-.7,-3.7],'A':[.15,-1.4,4.1,-.7,.3],'dt':[.15,-1.4,4.1,-.7,-3.9]}
al=np.ones(len(n),bool); p=g.p.values
def sov(ty,m,x0,it=900): return minimize(lambda x:-logl(x,m,ty).sum(),x0,method='Nelder-Mead',options=dict(maxiter=it,xatol=2e-3,fatol=.05)).x
if __name__=='__main__':
    print('n',len(n)); R={}
    for ty in ('dt','B','A','AB'):
        x=sov(ty,al,S0[ty]); c=np.zeros(len(n))
        for q in np.unique(p): m=p==q; c[m]=logl(sov(ty,~m,x,120),m,ty)
        R[ty]=c; print('%-3s sivussa %.4f/heitto  kn %.2f tau %.2f  par %s'%(ty,c.mean(),np.exp(x[0]),np.exp(x[1]),np.exp(x[4:]).round(4)),flush=True)
        if ty=='AB': xb=x
    rng=np.random.default_rng(0); P=np.unique(p); d=np.array([(R['AB']-R['B'])[p==q].sum() for q in P]); b=[d[rng.integers(0,len(P),len(P))].sum() for _ in range(3000)]; print('AB - B yhteensä %.1f (90 %%, pelit arpoen %.1f..%.1f), peleittäin parempi %d/%d'%(d.sum(),*np.percentile(b,[5,95]),(d>0).sum(),len(P)))
