"""'Ei kivi' -verkko: z4 hienosäädettynä yhteen vastaukseen (kivi / ei kivi). Ristiintestaus pelien ryhmillä. python3 eikivi4.py osa askelia  (osa 0..3 = testiryhmä sivussa, -1 = kaikki)"""
import sys; sys.path[:0]=['/home/claude/tyo','/home/claude/tyo/app']; import numpy as np,pickle,jax,jax.numpy as jnp,optax,opeta as op,eikivi2 as e,cv2,time
RY=[('Turku_U','Turku_THeE'),('Turku_jwP','Turku_ggS70VYEv9Q','05','02'),('Hakkinen','Turku_o_L3uWbAekI','Turku_m10qKHh1H5A','Ahrenberg','06'),('Video1','Turku_2X3Nlo6JJcg','Turku_jOIdpCZJtmU','Turku_N6','09')]
def lisaa(K,rng):
    o=[]
    for x in K:
        sc=np.exp(rng.normal(0,.06)); M=cv2.getRotationMatrix2D((39.5,39.5),0,sc); M[0,2]+=-12+np.clip(rng.normal(0,3.5),-11,11); M[1,2]+=-12+np.clip(rng.normal(0,4.5),-11,11); y=cv2.warpAffine(x,M,(56,56),borderMode=cv2.BORDER_REFLECT); y=y[:,::-1] if rng.random()<.5 else y
        if rng.random()<.5: y=op.savy(np.ascontiguousarray(y),rng)
        if rng.random()<.25: y=cv2.GaussianBlur(y,(0,0),rng.uniform(.4,1.2))
        o.append(np.clip((y.astype(np.float32)-128)*np.exp(rng.normal(0,.18))+128+rng.normal(0,14)+rng.normal(0,7,3)+rng.normal(0,rng.uniform(0,5),y.shape),0,255))
    return np.stack(o).astype(np.float32)/255-.5
def logit(P,x): return op.eteen(P,x)[1]@P['k/w']+P['k/b']
def ennusta(P,K):
    f=jax.jit(lambda x:logit(PJ,x)); PJ={k:jnp.asarray(v) for k,v in P.items()}; o=[]
    for a in range(0,len(K),256):
        x=np.asarray(K[a:a+256],np.float32)/255-.5; n=len(x); x=np.pad(x,((0,256-n),(0,0),(0,0),(0,0))); o.append((np.asarray(f(x))[:n]+np.asarray(f(x[:,:,::-1]))[:n])/2)
    return np.concatenate(o)
def opeta(O,T,B=64,lr=4e-4,siemen=0):
    rng=np.random.default_rng(siemen); Z=dict(np.load('z4.npz')); P={k:jnp.asarray(v) for k,v in Z.items()}; P['k/w']=jnp.zeros(128); P['k/b']=jnp.zeros(()); sch=optax.warmup_cosine_decay_schedule(0,lr,50,T,lr*.03); opt=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(sch,weight_decay=3e-3)); S=opt.init(P)
    @jax.jit
    def askel(P,S,x,y):
        def L(P): z=logit(P,x); return (jnp.maximum(z,0)-z*y+jnp.log1p(jnp.exp(-abs(z)))).mean()
        l,g=jax.value_and_grad(L)(P); u,S=opt.update(g,S,P); return optax.apply_updates(P,u),S,l
    ei=[o for o in O if not o['y']]; va=[o for o in O if o['y'] and o['varma']]; vk=[o for o in O if o['y'] and not o['varma']]; t0=time.time(); ls=[]
    for k in range(T):
        ry=[(ei,B//2),(va,B//4),(vk,B-B//2-B//4)]; x=[];y=[]
        for G,n in ry:
            for _ in range(n): o=G[rng.integers(len(G))]; x.append(o['K'][rng.integers(len(o['K']))]); y.append(o['y'])
        P,S,l=askel(P,S,lisaa(x,rng),jnp.asarray(y,jnp.float32)); ls.append(float(l))
        if (k+1)%100==0: print('askel',k+1,'tappio %.3f'%np.mean(ls[-100:]),'%.0f ms'%(1e3*(time.time()-t0)/(k+1)),flush=True)
    return {k:np.asarray(v) for k,v in P.items()}
if __name__=='__main__':
    osa,T=int(sys.argv[1]),int(sys.argv[2]); O=e.aineisto(); t=[o for o in O if osa>=0 and o['peli'] in RY[osa]]; a=[o for o in O if o not in t] if osa<0 else [o for o in O if o['peli'] not in RY[osa]]; P=opeta(a,T); np.savez(f'ek_{osa if osa>=0 else "kaikki"}.npz',**P)
    if t:
        n=[len(o['K']) for o in t]; z=ennusta(P,np.concatenate([o['K'] for o in t])[:,12:68,12:68]); c=np.cumsum([0]+n); R=[(o['peli'],o['h'],o['paa'],o['y'],o['varma'],z[c[i]:c[i+1]]) for i,o in enumerate(t)]; pickle.dump(R,open(f'ek_{osa}.pkl','wb'))
        for nm,q in (('ei kivi',lambda r:not r[3]),('varma kivi',lambda r:r[3] and r[4]),('vaikea kivi',lambda r:r[3] and not r[4])):
            r=[x for x in R if q(x)]
            if r: v=np.concatenate([x[5] for x in r]); m=np.array([x[5].mean() for x in r]); print(nm,len(r),'kuvat <0: %.1f %%'%(100*np.mean(v<0)),'sarjat <0:',int((m<0).sum()),'<-1:',int((m<-1).sum()),flush=True)
