import numpy as np
from scipy.ndimage import gaussian_filter1d as g,uniform_filter1d as u
M=np.load('liike_bLgm.npy'); fs=4
def valm(x): x=np.log(2e-3+x); return g(x,3)-g(x,160)
def rata(a,b,lo=-40,hi=260,W=60,st=10,lam=.012):
    a,b=valm(a),valm(b); n=len(a); ks=np.arange(lo*fs,hi*fs+1,2); T=np.arange(0,n,st*fs); w=int(2*W*fs)
    C=np.zeros((len(T),len(ks))); ma=u(a,w); va=u(a*a,w)-ma**2
    for i,k in enumerate(ks):      # a(t) ~ b(t-k)
        s=np.zeros(n); 
        if k>=0: s[k:]=b[:n-k]
        else: s[:k]=b[-k:]
        ms=u(s,w); vs=u(s*s,w)-ms**2; C[:,i]=((u(a*s,w)-ma*ms)/np.sqrt(np.maximum(va*vs,1e-6)))[T]
    D=C[0].copy(); B=[]; J=lam*np.minimum(np.abs(ks[:,None]-ks[None])/fs,30)       # hyppysakko
    for i in range(1,len(T)): q=D[None]-J; j=q.argmax(1); B.append(j); D=q[np.arange(len(ks)),j]+C[i]
    p=[D.argmax()]
    for j in B[::-1]: p.append(j[p[-1]])
    p=np.array(p[::-1]); return T/fs,ks[p]/fs,C[np.arange(len(T)),p]
if __name__=='__main__':
    t,l,c=rata(M[:,0],M[:,2]); t2,l2,c2=rata(M[:,1],M[:,3]); np.savez('viive_bLgm.npz',t=t,vasen=l,cv=c,oikea=l2,co=c2)
    for i in range(0,len(t),20): print('%5d  vasen %+6.1f (%.2f)   oikea %+5.1f (%.2f)'%(t[i],l[i],c[i],l2[i],c2[i]))
    print('vasen max',l.max(),'aika',t[l.argmax()],'osuus yli 5 s',(abs(l)>5).mean().round(2),'oikea max',abs(l2).max())
    f=M[:,0]<.0005; r=np.diff(np.r_[0,f.astype(int),0]); a,b=np.where(r==1)[0],np.where(r==-1)[0]; q=sorted([((y-x)/fs,x/fs) for x,y in zip(a,b) if y-x>40],reverse=True)[:8]; print('vasen iso kuva täysin paikallaan (kesto, alku):',q)
