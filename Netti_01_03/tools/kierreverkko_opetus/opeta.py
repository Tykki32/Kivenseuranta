"""Kierreverkon opetus (JAX, CPU): hienosäätö repon 'pieni'-verkosta. Aineisto: aineisto_*.npz (kuvat 80x80, kulma, sigma, sarja, domain)."""
import numpy as np,cv2,time,sys,os,json,argparse
import jax,jax.numpy as jnp,optax,kulmaverkko as kv
KN=("c1a","c1b","c2a","c2b","c3a","c3b")
def eteen(P,x):
    for n in KN:
        x=jax.nn.relu(jax.lax.conv_general_dilated(x,P[n+'/w'],(1,1),'SAME',dimension_numbers=('NHWC','HWIO','NHWC'))+P[n+'/b'])
        if n.endswith('b'): x=jax.lax.reduce_window(x,-jnp.inf,jax.lax.max,(1,2,2,1),(1,2,2,1),'VALID')
    x=jax.nn.relu(x.reshape(x.shape[0],-1)@P['d1/w']+P['d1/b']); return x@P['d2/w']+P['d2/b'],x
KUL=np.arange(0,180,3.); SIIRTO=float(os.environ.get("SIIRTO","1"))   # siirtolisäyksen kerroin
KIERTO=float(os.environ.get("KIERTO","0"))   # 0 = ei kuvan kiertoa (matala kamera: kahva on pystyssä, joten käännetty kuva ei vastaa kääntynyttä kiveä)
KIERTO_T=float(os.environ.get("KIERTO_T",os.environ.get("KIERTO","0")))
NORMI=os.environ.get("NORMI","0")=="1"; VARI=float(os.environ.get("VARI","0"))   # esikäsittely: kuvakohtainen kirkkauden ja kontrastin tasaus; opetuksessa sävyn arvonta (osuus kuvista)
def normita(X):
    """X (n,h,w,3) arvoina 0..255 -> verkon syöte. NORMI: keskiarvo 0 ja hajonta 0,25 kuvakohtaisesti (värien erot säilyvät)."""
    X=np.asarray(X,np.float32)
    if not NORMI: return X/255-.5
    m=X.mean((1,2,3),keepdims=True); return (X-m)/(X.std((1,2,3),keepdims=True)+8.)*.25
def savy(x,rng):
    """Kivien värin arvonta: sävyä kierretään satunnaisesti, kirkkaus säilyy."""
    h=cv2.cvtColor(x,cv2.COLOR_BGR2HSV); h[...,0]=(h[...,0].astype(int)+int(rng.integers(0,180)))%180; h[...,1]=np.clip(h[...,1]*rng.uniform(.4,1.1),0,255).astype(np.uint8); return cv2.cvtColor(h,cv2.COLOR_HSV2BGR)
def tavoite(a,s):
    d=np.radians(2*(KUL[None]-a[:,None])); k=1/(4*np.radians(s)**2); l=k[:,None]*(np.cos(d)-1); p=np.exp(l); return (p/p.sum(1,keepdims=True)).astype(np.float32)
def lisays(im,a,rng,kova=True,turku=None):
    n=len(im); X=np.empty((n,56,56,3),np.float32); a=a.copy(); c=39.5
    for i in range(n):
        x=im[i]; r=(rng.normal(0,8) if rng.random()<.35 else 0.)*(KIERTO if turku is None or not turku[i] else KIERTO_T); dx,dy=np.clip([rng.normal(0,1.8*SIIRTO),rng.normal(0,2.4*SIIRTO)],-11,11); sc=np.exp(rng.normal(0,.05))
        M=cv2.getRotationMatrix2D((c,c),r,sc); M[0,2]+=27.5-c+dx; M[1,2]+=27.5-c+dy; x=cv2.warpAffine(x,M,(56,56),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT); a[i]+=r
        if rng.random()<.5: x=x[:,::-1]; a[i]=-a[i]
        if VARI and rng.random()<VARI: x=savy(np.ascontiguousarray(x),rng)
        x=x.astype(np.float32)
        if kova:
            if rng.random()<.25: x=cv2.GaussianBlur(x,(0,0),rng.uniform(.4,1.1)) if rng.random()<.5 else cv2.blur(x,(1,int(rng.integers(2,5))))
            x=(x-128)*np.exp(rng.normal(0,.15))+128+rng.normal(0,12)+rng.normal(0,6,3)
            if rng.random()<.15:   # harja / jalka kahvan päällä
                p1=rng.uniform(0,56,2); an=rng.uniform(0,np.pi); q=np.array([np.cos(an),np.sin(an)])*80; vari=[(20,20,20),(170,170,175),(120,140,200)][rng.integers(3)]
                x=cv2.line(np.ascontiguousarray(x),tuple((p1-q).astype(int).tolist()),tuple((p1+q).astype(int).tolist()),tuple(float(v) for v in vari),int(rng.integers(2,9)))
            x=x+rng.normal(0,rng.uniform(0,5),x.shape)
        X[i]=np.clip(x,0,255)
    return normita(X),a%180
def opeta(kuvat,kulma,sigma,sarja,dom,askelta=4000,lr=6e-4,B=96,alku='kulmaverkko_paino_pieni.npz',siemen=0,loki=print,ihm=None,ihm_osuus=.08,wd=1e-3,paino=None):
    rng=np.random.default_rng(siemen); P={k:jnp.asarray(v) for k,v in (kv.lataa(alku)['P'] if isinstance(alku,str) else alku).items()}
    if alku is None: raise SystemExit
    sch=optax.warmup_cosine_decay_schedule(0,lr,200,askelta,lr*.02); opt=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(sch,weight_decay=wd)); S=opt.init(P); ema=P
    @jax.jit
    def askel(P,S,ema,x,y,key):
        def L(P):
            z,h=eteen(P,x); return -(y*jax.nn.log_softmax(z)).sum(1).mean()
        l,g=jax.value_and_grad(L)(P); u,S=opt.update(g,S,P); P=optax.apply_updates(P,u); return P,S,jax.tree.map(lambda a,b:.998*a+.002*b,ema,P),l
    # otanta: domain tasan (juuri), sarja tasan
    ds,dc=np.unique(dom,return_counts=True); idx=[]; pr=np.zeros(len(kuvat))
    for d,cn in zip(ds,dc):
        m=dom==d; s,inv,cs=np.unique(sarja[m],return_inverse=True,return_counts=True); pr[m]=(1/np.sqrt(cs[inv])); pr[m]*=np.sqrt(len(s))/pr[m].sum()
    if paino is not None: pr=pr*paino
    pr/=pr.sum(); cdf=np.cumsum(pr); t0=time.time(); ls=[]; key=0
    for k in range(askelta):
        nh=int(B*ihm_osuus) if ihm is not None else 0; i=np.minimum(np.searchsorted(cdf,rng.random(B-nh)),len(cdf)-1); im,a,s=kuvat[i],kulma[i],sigma[i]
        if nh: j=rng.integers(0,len(ihm[0]),nh); im=np.concatenate([im,ihm[0][j]]); a=np.r_[a,ihm[1][j]]; s=np.r_[s,np.full(nh,4.)]
        tu=np.r_[np.char.startswith(np.asarray(dom)[i].astype(str),'T'),np.zeros(nh,bool)]; x,a=lisays(im,a.astype(float),rng,turku=tu); P,S,ema,l=askel(P,S,ema,x,tavoite(a,s),key); ls.append(float(l))
        if (k+1)%250==0: loki('askel %d tappio %.3f  %.0f ms/askel'%(k+1,np.mean(ls[-250:]),(time.time()-t0)/(k+1)*1e3),flush=True)
    return {k:np.asarray(v) for k,v in ema.items()}
def ennusta(P,kuvat,tta=True,B=256):
    f=jax.jit(lambda x:jax.nn.log_softmax(eteen({k:jnp.asarray(v) for k,v in P.items()},x)[0])); c=slice(12,68) if kuvat.shape[1]==80 else slice(None); K=kuvat[:,c,c]; o=[]
    for a in range(0,len(K),B):
        x=normita(K[a:a+B]); n=len(x); x=np.pad(x,((0,B-n),(0,0),(0,0),(0,0))) if n<B else x; l=np.asarray(f(x))
        if tta: l=(l+np.asarray(f(x[:,:,::-1]))[:,(-np.arange(60))%60])/2
        l=l[:n]; p=np.exp(l-l.max(1,keepdims=True)); o.append(p/p.sum(1,keepdims=True))
    return np.concatenate(o).astype(np.float32)
