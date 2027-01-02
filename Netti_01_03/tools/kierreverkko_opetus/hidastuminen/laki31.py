"""Yhteinen sovitus: kaukopään sarjojen kulmat (myös hitaat vauhdit) + päästä päähän -kiertymät. Pelit ristiin (5 osaa)."""
import numpy as np,pandas as pd,numba as nb,sys,pickle,time; from scipy.optimize import minimize; import laki20 as L,laki21 as Z,laki30 as Y
R=Z.R; G=Z.G; S=Y.S; fo=dict(zip(R.peli,R.f)); SF=np.array([fo.get(s[0],-9) for s in S]); tt=np.concatenate([s[2] for s in S]); vv=np.concatenate([s[3] for s in S]); al=np.concatenate([s[4] for s in S]); gg=np.concatenate([s[5] for s in S]); a=np.r_[0,np.cumsum([len(s[2]) for s in S])]; i0=np.array(Y.I0); om=np.array([s[6] for s in S])
@nb.njit(cache=True)
def hid(w,v,x,m):
    if m==0: return (np.exp(x[0])+np.exp(x[1])*w)*v**-x[2]
    if m==1: return np.exp(x[0])*(w/70)**x[1]*v**-x[2]
    if m==2: return (np.exp(x[0])+np.exp(x[1])*w)*(v*v+x[2]*x[2])**(-x[3]/2)
    if m==3: return np.exp(x[0])*v**-x[2]+np.exp(x[1])*w*v**-x[3]
    if m==4: return (np.exp(x[0])+np.exp(x[1])*w)*v**(-x[2]-x[3]*np.log(v))
    return 0.
@nb.njit(cache=True)
def rata(t,v,i0,om,k,x,m,out):
    n=len(t); out[i0]=0.
    for su in(1,-1):
        w=om; th=0.; i=i0
        while 0<=i+su<n:
            h=t[i+su]-t[i]; a=k*hid(w,v[i],x,m) if w>.2 else 0.; w2=max(w-h*a,0.); b=k*hid(w2,v[i+su],x,m) if w2>.2 else 0.; wn=max(w-h*(a+b)/2,0.); th+=h*(w+wn)/2; w=wn; i+=su; out[i]=th
@nb.njit(cache=True)
def sovita(t,v,al,g,i0,om0,sg,x,m,tau,sk):
    n=len(t); A=np.empty(n);B=np.empty(n);C=np.empty(n); om=om0; lk=0.; best=1e18; th0=0.; po=om;pk=lk; D=np.eye(3)
    for it in range(8):
        rata(t,v,i0,om,np.exp(lk),x,m,A); rata(t,v,i0,om+.3,np.exp(lk),x,m,B); rata(t,v,i0,om,np.exp(lk+.03),x,m,C)
        if it==0:
            p=0.;q=0.
            for i in range(n):
                if g[i]: z=np.radians(2*(al[i]-sg*A[i])); p+=np.cos(z); q+=np.sin(z)
            th0=np.degrees(np.arctan2(q,p))/2
        h00=1e-9;h01=0.;h02=0.;h11=1e-6;h12=0.;h22=1/tau**2;b0=0.;b1=0.;b2=-lk/tau**2; E=.5*(lk/tau)**2
        for i in range(n):
            if not g[i]: continue
            e=(al[i]-sg*A[i]-th0+90)%180-90; u=1+(e/sk)**2/3; w=1/u/(sk*sk)/6.; E+=2*np.log(u)/6.; J1=sg*(B[i]-A[i])/.3; J2=sg*(C[i]-A[i])/.03; h00+=w;h01+=w*J1;h02+=w*J2;h11+=w*J1*J1;h12+=w*J1*J2;h22+=w*J2*J2;b0+=w*e;b1+=w*e*J1;b2+=w*e*J2
        H=np.array([[h00,h01,h02],[h01,h11,h12],[h02,h12,h22]])
        if E<best: best=E; po=om;pk=lk; D=H
        s=np.linalg.solve(H,np.array([b0,b1,b2])); th0+=s[0]; om=min(max(om+s[1],1.),700.); lk+=min(max(s[2],-.5),.5)
    return best+.5*np.log(np.linalg.det(D)),po,pk
@nb.njit(cache=True,parallel=True)
def kaikki(a,ii,t,v,al,g,i0,om,x,m,tau,out):
    for j in nb.prange(len(ii)): i=ii[j]; p,q=a[i],a[i+1]; out[j,0],out[j,1],out[j,2]=sovita(t[p:q],v[p:q],al[p:q],g[p:q],i0[i],abs(om[i]),np.sign(om[i]),x,m,tau,1.5)
def kauko(x,m,ii,tau=.13): o=np.empty((len(ii),3)); kaikki(a,ii,tt,vv,al,gg,i0,om,np.asarray(x,float),m,tau,o); return o
lA,lB=np.log(.67),np.log(.0133)
M={'(A+Bw)/v':(0,[lA,lB],lambda x:np.r_[x,1.]),'(A+Bw)v^-q':(0,[lA,lB,.9],lambda x:x),'C w^p v^-q':(1,[np.log(1.5),.55,.85],lambda x:x),'(A+Bw)(v2+v02)^-q/2':(2,[lA,lB,.3,1.],lambda x:x),'A v^-a + B w v^-b':(3,[lA,lB,.8,.9],lambda x:x),'(A+Bw) v^-(q+r ln v)':(4,[lA,lB,.9,.1],lambda x:x)}
def laki(nm): 
    m,x0,ex=M[nm]; return (lambda w,v,x:{0:lambda x:(np.exp(x[0])+np.exp(x[1])*w)*v**-x[2],1:lambda x:np.exp(x[0])*(w/70)**x[1]*v**-x[2],2:lambda x:(np.exp(x[0])+np.exp(x[1])*w)*(v*v+x[2]**2)**(-x[3]/2),3:lambda x:np.exp(x[0])*v**-x[2]+np.exp(x[1])*w*v**-x[3],4:lambda x:(np.exp(x[0])+np.exp(x[1])*w)*v**(-x[2]-x[3]*np.log(v))}[m](ex(x)),x0)
for nm in M: L.LAIT[nm]=laki(nm)
NU=[np.log(.13),np.log(12.),np.log(2.2),np.log(.5),5.,1.3]
def osat(nm,x,nu,mR,ii): m,_,ex=M[nm]; Q=R[mR]; return L.uskott(nm,Q,Z.osa(G,mR))[0](np.r_[x,nu]),-kauko(ex(np.asarray(x)),m,ii)[:,0]
def sov(nm,k):
    mR=(R.f!=k).values; ii=np.nonzero(SF!=k)[0]; x0=np.array(M[nm][1],float); ll,_=L.uskott(nm,R[mR],Z.osa(G,mR)); m,_,ex=M[nm]
    g=lambda x:1e9 if abs(x).max()>7 else -ll(np.r_[x,NU]).sum()+kauko(ex(x),m,ii)[:,0].sum(); n=len(x0); r=minimize(g,x0,method='Nelder-Mead',options=dict(maxfev=60*n,xatol=.002,fatol=.2,initial_simplex=x0+np.r_[np.zeros((1,n)),.08*np.eye(n)])); return r.x
if __name__=='__main__':
    t0=time.time(); T={}
    for nm in M:
        z=np.empty(len(R)); y=np.full(len(S),np.nan); X=sov(nm,-1); xs=[]
        for k in range(5): x=sov(nm,k); xs.append(x); e,f=osat(nm,x,NU,(R.f==k).values,np.nonzero(SF==k)[0]); z[(R.f==k).values]=e; y[SF==k]=f
        T[nm]=(X,xs,z,y); b=T['(A+Bw)/v']; print('%-22s'%nm,np.round(X,3),'| ristiin: päästä päähän %+.1f, kaukopään sarjat %+.1f'%((z-b[2]).sum(),np.nansum(y-b[3])),round(time.time()-t0),flush=True)
    pickle.dump(T,open('laki31.pkl','wb'))
