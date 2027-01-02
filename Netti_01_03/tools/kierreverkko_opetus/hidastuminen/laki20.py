"""Hidastumismallin sovitus lukituilla kiertymillä. Heitosta mitataan: kierre heittopäässä, kiertymä päästä päähän (täydet kulmat) ja kierre kaukopäässä."""
import numpy as np,pandas as pd
from scipy.optimize import minimize
w360=lambda x:(np.asarray(x)+180)%360-180
def taulu(f='laki20_paat.pkl',lo=1.5,yks=.75):
    d=pd.read_pickle(f); R=[]; d=d[(d.lo>=lo)&(d.yks>=yks)]
    for (p,h),g in d.groupby(['peli','h'],sort=False):
        N=g[g.paa=='n']; F=g[g.paa=='f']
        for n in N.itertuples():
            k=[f_ for f_ in F.itertuples() if 2<f_.ta-n.ta<35 and f_.vari==n.vari]
            if len(k)!=1 or k[0].va>=n.va or np.sign(k[0].om)!=np.sign(n.om) : continue
            f_=k[0]; s=np.sign(n.om); R.append(dict(ain=n.aineisto,peli=p,h=h,s=s,on=abs(n.om),sn=n.sd,of=abs(f_.om),sf=f_.sd,phi=s*(f_.th-n.th-180),T=f_.ta-n.ta,tn=n.tk,tan=n.ta,taf=f_.ta,tf=f_.tk,v1=n.va,v2=f_.va,lo=min(n.lo,f_.lo),vari=n.vari,c=n.c,nt=(n.t,n.v),ft=(f_.t,f_.v)))
    return pd.DataFrame(R)
def verkko(R,a=6,b=30,c=8,m=.25):
    """ajat ja nopeudet heiton alusta (heittopään mittaushetki) loppuun (kaukopään mittaushetki): (heitot, askeleet)"""
    T=[];V=[]
    for r in R.itertuples():
        x=np.linspace(r.tn,r.tan,a+1); y=np.linspace(0,1,b+1); z=np.linspace(r.taf,r.tf,c+1); e=1+m; V.append(np.r_[np.interp(x,*r.nt),((r.v1**e+(r.v2**e-r.v1**e)*y)**(1/e))[1:],np.interp(z,*r.ft)[1:]]); T.append(np.r_[x,(r.tan+(r.taf-r.tan)*y)[1:],z[1:]])
    return np.array(T),np.maximum(np.array(V),.1),a,a+b
LAIT=dict(
 nyky=(lambda w,v,x:(np.exp(x[0])+np.exp(x[1])*w)/v,[np.log(.57),np.log(.0157)]),
 koulutus=(lambda w,v,x:np.exp(x[0])*(w/70)**x[1]*v**-x[2],[np.log(1.46),.47,.74]),
 AB_q=(lambda w,v,x:(np.exp(x[0])+np.exp(x[1])*w)*v**-x[2],[np.log(.57),np.log(.0157),.9]),
 juuri=(lambda w,v,x:np.exp(x[0])*np.sqrt(w/70)*v**-.75,[np.log(1.46)]),
 suht=(lambda w,v,x:np.exp(x[0])*w/v,[np.log(.0246)]),
 vakio=(lambda w,v,x:np.exp(x[0])*w,[np.log(.021)]),
)
def aja(f,x,w0,k,G):
    """kiertymä ankkurien välillä ja kierre lopussa"""
    T,V,ia,ib=G; w=w0.copy(); th=np.zeros(len(w)); P=0.
    for j in range(T.shape[1]-1):
        h=T[:,j+1]-T[:,j]; f1=k*f(np.maximum(w,.5),V[:,j],x); w2=np.maximum(w-h*f1,0.); wn=np.maximum(w-h*(f1+k*f(np.maximum(w2,.5),V[:,j+1],x))/2,0.)
        if ia<=j<ib: th+=h*(w+wn)/2
        w=wn
    return th,w
def ennuste(f,x,R,G,tau,K=1.):
    """ennuste (kiertymä, loppukierre) heittopään kierteestä ja sen kovarianssi: heittopään virhe + heittokohtainen vaihtelu tau (ln k)"""
    w0=R.on.values; k=np.ones(len(R))*K; a=np.array(aja(f,x,w0,k,G)); b=(np.array(aja(f,x,w0+.5,k,G))-a)/.5; c=(np.array(aja(f,x,w0,k*1.02,G))-a)/.02; return a,b,c
def uskott(nimi,R,G,K=1.):
    f,y0=LAIT[nimi]; n=len(y0); tur=R.peli.str.startswith('Turku').values; s=R.s.values
    def osat(x):
        a,b,c=ennuste(f,x[:n],R,G,None,K); tau,sp,sq,se=np.exp(x[n:n+4]); hb=np.where(tur,x[n+4],x[n+5])*s
        sn2=R.sn.values**2+se**2; S00=b[0]**2*sn2+c[0]**2*tau**2+sp**2; S11=b[1]**2*sn2+c[1]**2*tau**2+R.sf.values**2+sq**2; S01=b[0]*b[1]*sn2+c[0]*c[1]*tau**2; e0=w360(R.phi.values-hb-a[0]); e1=R.of.values-a[1]; D=S00*S11-S01**2
        return a,e0,e1,S00,S01,S11,D
    def ll(x):
        a,e0,e1,S00,S01,S11,D=osat(x); q=(S11*e0**2-2*S01*e0*e1+S00*e1**2)/D; L=np.exp(-.5*q)/(2*np.pi*np.sqrt(D)); return np.log(.97*L+.03/360/60)
    return ll,osat
def sovitus(nimi,R,G,x0=None,ennakko=None,vapaa=('tau','sp','sq','se'),K=1.,harha=True,nuis=None):
    """Suurin uskottavuus. Lisäksi: tau = heittokohtainen vaihtelu, sp = kiertymän virhe (astetta), sq = kierteen lisävirhe kaukopäässä, se = heittopään lisävirhe, 3 % poikkeavia"""
    f,y0=LAIT[nimi]; n=len(y0); x0=np.r_[y0 if x0 is None else x0,nuis if nuis is not None else [np.log(.2),np.log(6.),np.log(1.5),np.log(1.),0.,0.]]; ll,osat=uskott(nimi,R,G,K)
    def g(x):
        if abs(x[n:n+4]).max()>6: return 1e9
        p=.5*((x[n:n+4]-np.log([.2,5.,1.5,1.]))**2/np.array([1.,.7,.7,.7])**2).sum()+.5*((x[n+4:]/5)**2).sum()
        if ennakko is not None: p+=ennakko(x[:n])
        return -ll(x).sum()+p
    r=minimize(g,x0,method='Powell',options=dict(maxiter=12,xtol=1e-3,ftol=1e-6)); r=minimize(g,r.x,method='Nelder-Mead',options=dict(maxfev=600,xatol=1e-3,fatol=.05)); return r.x,ll,osat
