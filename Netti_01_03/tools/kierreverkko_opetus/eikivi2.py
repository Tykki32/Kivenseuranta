"""'Ei kivi' -vastaus: logistinen osa verkon toiseksi viimeisen kerroksen päälle (kulmat eivät muutu). Testi: jokainen peli vuorollaan sivussa."""
import sys; sys.path[:0]=['/home/claude/tyo','/home/claude/tyo/app']; import numpy as np,pickle,glob,jax,jax.numpy as jnp,opeta as op,os
EI=[37,38,40,41,42,43,45,114,120,121,123,125,128,129,238,239,243,147,149,150,151,152,153,167,170,172,174,175,176,177,178,179,180,181,182,186,187,188,189,190,191,192,193,194,195,196,197,198,200,201,207,208,213,214,215,217,219,222,223,227,228,231,233,234,235]
OHI=[148,155,184,202,218,230,103,117,240]; EIP={(14,'f'),(59,'f'),(93,'f'),(96,'f'),(1019,'f'),(1059,'f'),(1083,'f')}
def aineisto():
    X=[o for f in sorted(glob.glob('EK_*.pkl')) for o in pickle.load(open(f,'rb'))]; L=pickle.load(open('ek_lista.pkl','rb')); L={(l[0],l[1],l[2]):i for i,l in enumerate(L)}; O=[]
    for o in X:
        k=(o['peli'],o['h'],o['paa'])
        if o['peli']=='Turku_jwP' and not o['varma']: y=0 if (o['h'],o['paa']) in EIP else 1
        elif o['varma']: y=1
        else:
            i=L[k]
            if i in OHI: continue
            y=0 if i in EI else 1
        O.append(dict(o,y=y))
    return O
def piirteet(P,K):
    f=jax.jit(lambda x:op.eteen(PJ,x)[1]); PJ={k:jnp.asarray(v) for k,v in P.items()}; o=[]
    for a in range(0,len(K),256): x=np.asarray(K[a:a+256],np.float32)/255-.5; n=len(x); x=np.pad(x,((0,256-n),(0,0),(0,0),(0,0))); o.append(np.asarray(f(x))[:n])
    return np.concatenate(o)
def lisaa(K,rng):
    import cv2; o=[]
    for x in K:
        dx,dy=np.clip([rng.normal(0,3),rng.normal(0,4)],-11,11); M=np.float32([[1,0,-12+dx],[0,1,-12+dy]]); y=cv2.warpAffine(x,M,(56,56),borderMode=cv2.BORDER_REFLECT); y=y[:,::-1] if rng.random()<.5 else y; o.append(np.clip((y.astype(np.float32)-128)*np.exp(rng.normal(0,.12))+128+rng.normal(0,10)+rng.normal(0,5,3),0,255).astype(np.uint8))
    return np.stack(o)
def sovita(F,y,w,l2=3e-3,n=400):
    import optax; m,s=F.mean(0),F.std(0)+.05; Z=jnp.asarray((F-m)/s); Y=jnp.asarray(y,jnp.float32); W=jnp.asarray(w/w.sum()); th=(jnp.zeros(F.shape[1]),jnp.zeros(())); opt=optax.adam(.02); S=opt.init(th)
    def L(t): z=Z@t[0]+t[1]; return (W*(jnp.maximum(z,0)-z*Y+jnp.log1p(jnp.exp(-abs(z))))).sum()+l2*(t[0]**2).sum()
    @jax.jit
    def a(t,S): g=jax.grad(L)(t); u,S=opt.update(g,S); return optax.apply_updates(t,u),S
    for _ in range(n): th,S=a(th,S)
    c=np.asarray(th[0])/s; return c,float(th[1]-(c*m).sum())
if __name__=='__main__':
    O=aineisto(); P=dict(np.load('z4.npz')); rng=np.random.default_rng(0); print('sarjoja kivi',sum(o['y'] for o in O),'ei kivi',sum(1-o['y'] for o in O))
    I=np.concatenate([[i]*len(o['K']) for i,o in enumerate(O)]); K=np.concatenate([o['K'] for o in O]); F=piirteet(P,K[:,12:68,12:68]); ei=np.array([O[i]['y']==0 for i in I]); A=[F]; Ia=[I]
    A.append(piirteet(P,lisaa(K,rng))); Ia.append(I)
    for _ in range(6): A.append(piirteet(P,lisaa(K[ei],rng))); Ia.append(I[ei])
    np.savez('eikivi_piirteet.npz',F=np.concatenate(A).astype(np.float16),I=np.concatenate(Ia),n0=len(F)); pickle.dump([dict((k,v) for k,v in o.items() if k!='K') for o in O],open('eikivi_sarjat.pkl','wb')); print('piirteitä',F.shape,flush=True)
