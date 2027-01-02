"""Hidastumisen muoto hitaassa vauhdissa: kaukopään kulmalukemat sarjan sisällä (kierre, kulma ja kerroin vapaat joka heitossa), rinnalla päästä päähän -aineisto."""
import numpy as np,pandas as pd,numba as nb,sys; from scipy.optimize import minimize
d=pd.read_pickle('laki20_paat.pkl'); d=d[d.paa=='f']
S=[]
for r in d.itertuples():
    g=(r.c_>.7)&(r.v>.02); t=r.t[g]; 
    if g.sum()<25: continue
    S.append((r.peli,r.h,r.t,np.maximum(r.v,.02),r.al.astype(float),g,r.om,r.tk,r.t[g][-1]-r.t[g][0]))
print(len(S),'sarjaa, kesto',np.percentile([s[8] for s in S],[5,50,95]).round(1),'pienin vauhti',np.percentile([s[3][s[5]].min() for s in S],[5,25,50,75]).round(2))
@nb.njit(cache=True)
def hid(w,v,x): return (x[0]+x[1]*w)*(v*v+x[2]*x[2])**(-x[3]/2)
@nb.njit(cache=True)
def rata(t,v,i0,om,k,x,out):
    n=len(t); out[i0]=0.
    for su in(1,-1):
        w=om; th=0.; i=i0
        while 0<=i+su<n:
            h=t[i+su]-t[i]; a=k*hid(w,v[i],x) if w>0 else 0.; w2=max(w-h*a,0.); b=k*hid(w2,v[i+su],x) if w2>0 else 0.; wn=max(w-h*(a+b)/2,0.); th+=h*(w+wn)/2; w=wn; i+=su; out[i]=th
@nb.njit(cache=True)
def sovita(t,v,al,g,i0,om0,sg,x,tau,sk):
    """kustannus (robusti, 1,5 asteen lukuvirhe), kun kierre, kulma ja ln k vapaat"""
    n=len(t); A=np.empty(n);B=np.empty(n);C=np.empty(n); om=om0; lk=0.; best=1e18; th0=0.; res=np.zeros(n); par=(om,lk)
    for it in range(12):
        rata(t,v,i0,om,np.exp(lk),x,A); rata(t,v,i0,om+.3,np.exp(lk),x,B); rata(t,v,i0,om,np.exp(lk+.03),x,C)
        if it==0:
            p=0.;q=0.
            for i in range(n):
                if g[i]: z=np.radians(2*(al[i]-sg*A[i])); p+=np.cos(z); q+=np.sin(z)
            th0=np.degrees(np.arctan2(q,p))/2
        H=np.zeros((3,3)); b=np.zeros(3); L=.5*(lk/tau)**2; H[2,2]=1/tau**2; b[2]=-lk/tau**2; H[0,0]=1e-9;H[1,1]=1e-6
        for i in range(n):
            if not g[i]: continue
            e=(al[i]-sg*A[i]-th0+90)%180-90; w=1/(1+(e/sk)**2/3)/(sk*sk)/6.; L+=2*np.log(1+(e/sk)**2/3)/6.; J=np.array([1.,sg*(B[i]-A[i])/.3,sg*(C[i]-A[i])/.03]); 
            for a_ in range(3):
                b[a_]+=w*e*J[a_]
                for c_ in range(3): H[a_,c_]+=w*J[a_]*J[c_]
            res[i]=e
        if L<best: best=L; par=(om,lk); D=H.copy()
        s=np.linalg.solve(H,b); th0+=s[0]; om=min(max(om+s[1],1.),700.); lk+=min(max(s[2],-.5),.5)
    return best+.5*np.log(np.linalg.det(D)),par[0],par[1]
I0=[int(np.argmin(abs(s[2]-s[7]))) for s in S]
def kaikki(x,tau=.13,sk=1.5,m=None):
    return np.array([sovita(s[2],s[3],s[4],s[5],i0,abs(s[6]),float(np.sign(s[6])),x,tau,sk) for s,i0 in zip(S,I0)])
if __name__=='__main__':
    V={'nykyinen (A+Bw)/v':[.57,.0157,0.,1.],'uusi (A+Bw)/v':[.671,.0133,0.,1.],'v0q':[np.exp(.046),np.exp(-3.873),.822,1.567],'v^-.75':[.6,.0145,0.,.75],'ei riipu v':[.45,.01,0.,0.]}
    vm=np.array([s[3][s[5]].min() for s in S]); O={k:kaikki(np.array(x)) for k,x in V.items()}; b=O['nykyinen (A+Bw)/v'][:,0]
    for k,o in O.items():
        print('%-20s parannus nykyiseen %.1f |'%(k,(b-o[:,0]).sum()),'pienimmän vauhdin mukaan',{h:round(float((b-o[:,0])[(vm>=l)&(vm<u)].sum()),1) for h,l,u in(('<.1',0,.1),('.1-.3',.1,.3),('.3-.6',.3,.6),('.6-1',.6,1),('>1',1,9))},'ln k mediaani',{h:round(float(np.median(o[(vm>=l)&(vm<u),2])),3) for h,l,u in(('<.1',0,.1),('.1-.3',.1,.3),('.3-.6',.3,.6),('.6-1',.6,1),('>1',1,9))},flush=True)
    print('sarjoja',[int(((vm>=l)&(vm<u)).sum()) for l,u in((0,.1),(.1,.3),(.3,.6),(.6,1),(1,9))])
