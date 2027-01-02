"""2. vaihe: kahvan suunnan pää iso7:n päälle (konvoluutiokerrokset jäädytetty). Merkinnät: heittopään sääntö + hidastumismalli; kaukopää hyväksytään vain, kun malli ja pelkästä heittopäästä oppinut pää ovat samaa mieltä."""
import sys,time,json,pickle; sys.path.insert(0,'paketti8'); import numpy as np
sys.argv=['x','--data','paketti3/data','--ulos','/tmp/luk','--nimi','k','--harja','.07','--peitto','.25','--varit','.4']
import kouluta as Q,merkinnat as M,jax,jax.numpy as jnp,cv2
from concurrent.futures import ThreadPoolExecutor
X=np.load('paketti3/data/indeksi.npz'); M0=json.loads(bytes(X['meta']).decode()); al=X['alku']; raw=np.memmap('paketti3/data/kuvat.bin',np.uint8,'r'); aa=np.r_[0,np.cumsum([m['n'] for m in M0])]; q=np.load('/tmp/ope_i7.npz'); ix=q['ix']; p=q['p'].astype(np.float32); EI={'09','09_b','Turku_THeE','Turku_THeE_b','02','06','Turku_jwS','Turku_v2_Nru4oxJjcR4','Turku_v2_mlPgS6GWABg','Turku_v2_jwE8dAViw2s'}; meta=[m for m in M0 if m['peli'] not in EI]; G=list(dict.fromkeys(m['peli'] for m in meta)); L=(1.462,.465,.744); rng=np.random.default_rng(0)
Pn={k:jnp.asarray(x,jnp.float32) for k,x in np.load('tulos7/iso7_paras.npz').items() if '/' in k}
@jax.jit
def konv(x):                                                      # x -0,5...0,5
    for nn in Q.KN:
        x=jax.nn.relu(jax.lax.conv_general_dilated(x,Pn[nn+'/w'],(1,1),'SAME',dimension_numbers=('NHWC','HWIO','NHWC'))+Pn[nn+'/b'])
        if nn.endswith('b'): x=jax.lax.reduce_window(x,-jnp.inf,jax.lax.max,(1,2,2,1),(1,2,2,1),'VALID')
    return x.reshape(x.shape[0],-1).astype(jnp.float16)
pura=lambda i:cv2.imdecode(raw[al[i]:al[i+1]],1)[2:78,2:78]; ex=ThreadPoolExecutor(2)
def kuvat(I): return np.stack(list(ex.map(pura,I)))
def piirteet(I): return np.concatenate([np.asarray(konv(jnp.asarray(kuvat(I[a:a+512])[:,10:66,10:66]).astype(jnp.float32)/255-.5)) for a in range(0,len(I),512)])
b=np.arange(60)*3.
def paa(Xf,f,pb,vis,w,askelia,lr=6e-4,siemen=0,H=128,pud=.6,tila=None):
    mu,sd=tila or (Xf[::max(1,len(Xf)//4000)].astype(np.float32).mean(0),Xf[::max(1,len(Xf)//4000)].astype(np.float32).std(0)+.05); cdf=np.cumsum(w/w.sum()); r=np.random.default_rng(siemen); W=dict(a=jax.random.normal(jax.random.PRNGKey(siemen),(Xf.shape[1],H))*.02,b=jnp.zeros(H),c=jnp.zeros((H,60)),d=jnp.zeros(60)); m=jax.tree.map(jnp.zeros_like,W); q=jax.tree.map(jnp.zeros_like,W); ls=[]
    @jax.jit
    def askel(W,m,q,x,a,pb,vi,n_,av,lr):
        y=jax.nn.softmax((jnp.cos(jnp.radians(2*(b-a[:,None])))-1)/(4*jnp.radians(5.)**2)); u=jnp.cos(jnp.radians(b-a[:,None]))>0; t=.5+(pb-.5)*vi; t=jnp.where(u,t[:,None],1-t[:,None]); x=(x.astype(jnp.float32)-mu)/sd; x=x*jax.random.bernoulli(av,pud,x.shape)/pud
        def f(W): z=jax.nn.relu(x@W['a']+W['b'])@W['c']+W['d']; return (y*(jnp.maximum(z,0)-z*t+jnp.log1p(jnp.exp(-abs(z))))).sum(1).mean()
        l,g=jax.value_and_grad(f)(W); m=jax.tree.map(lambda a,b:.9*a+.1*b,m,g); q=jax.tree.map(lambda a,b:.999*a+.001*b*b,q,g); return jax.tree.map(lambda w,a,b:w-lr*(a/(1-.9**n_)/(jnp.sqrt(b/(1-.999**n_))+1e-8)+3e-3*w),W,m,q),m,q,l
    for n_ in range(1,askelia+1): j=np.searchsorted(cdf,r.random(256)).clip(0,len(f)-1); W,m,q,l=askel(W,m,q,jnp.asarray(Xf[j]),jnp.asarray(f[j]),jnp.asarray(pb[j]),jnp.asarray(vis[j]),n_,jax.random.PRNGKey(n_),lr*min(1,n_/50)*(.03+.97*.5*(1+np.cos(np.pi*n_/askelia)))); ls.append(float(l)) if n_%50==0 else 0
    print('   tappio',np.round(np.mean(ls[:3]),3),'->',np.round(np.mean(ls[-5:]),3),flush=True); W={k:np.asarray(v) for k,v in W.items()}; A_=W['a']/sd[:,None]; return dict(a=A_.astype(np.float32),b=(W['b']-mu@A_).astype(np.float32),c=W['c'],d=W['d'])
def z60(W,Xf): return np.concatenate([np.maximum(Xf[a:a+4096].astype(np.float32)@W['a']+W['b'],0)@W['c']+W['d'] for a in range(0,len(Xf),4096)])
def luku(z,F): y=np.exp(-.5*(((b-F[:,None]+90)%180-90)/8)**2); y/=y.sum(1,keepdims=True); return (y*np.where(np.cos(np.radians(b-F[:,None]))>0,z,-z)).sum(1)
def tasapaino(f,ryh):                                             # molemmat puolikkaat ja kaikki kulmat yhtä usein, heittopää/kaukopää ja hallit tasan
    w=np.zeros(len(f)); l=(f//15).astype(int)%24
    for r in np.unique(ryh): k=ryh==r; h=np.bincount(l[k],minlength=24)+20.; w[k]=(1/h)[l[k]]; w[k]/=w[k].sum()
    return w
if __name__=='__main__':
    t0=time.time(); D=M.Aineisto(meta,X['t'][ix],X['Y'][ix],X['v'][ix]); A,R,pr,T,K,Sg,Ti,Nk=M.merkitse(D,G,p,p,L,None,p); F,Pb,T2=M.suunnat(D,G,A,L); print({k:(round(float(v),2)) for k,v in T2.items()},round(time.time()-t0),flush=True); S=np.concatenate([np.full(m['n'],i) for i,m in enumerate(meta)]); near=np.array([m['paa']=='n' for m in meta])[S]; tur=np.array([m['peli'].startswith('Turku') for m in meta])[S]; c=M.lukemat(p)[1]; hyva=Ti&(c>.6)
    # a) enintään 16 kuvaa sarjasta, puhtaat piirteet
    I=np.nonzero(hyva)[0]; I=I[rng.permutation(len(I))]; o=np.argsort(S[I],kind='stable'); I=I[o]; nro=np.arange(len(I))-np.r_[0,np.nonzero(np.diff(S[I]))[0]+1][np.cumsum(np.r_[0,np.diff(S[I])>0])]; I=I[nro<16]; Xa=piirteet(ix[I]); print('piirteet',Xa.shape,round(time.time()-t0),flush=True)
    nn=near[I]&(Pb[I]>.9); W0=paa(Xa[nn],F[I][nn],Pb[I][nn],np.ones(nn.sum()),tasapaino(F[I][nn],tur[I][nn].astype(int)),2000); lo=luku(z60(W0,Xa),F[I]); SS=S[I]
    # b) yhteispäätös kaukopäästä: pelkästä heittopäästä oppinut pää + malli
    P2=Pb.copy(); st=dict(samaa=0,eri=0,verkko=0,epaselva=0); eri=[]
    for j in np.unique(SS[~near[I]]):
        w=SS==j; m=lo[w].mean(); o_=(lo[w]>0).mean(); pj=D.suunta[j]['p'] if j in D.suunta else .5; y=D.vali(j); full=F[y] if j in D.suunta else A[y]%180
        if j in D.suunta: full=D.suunta[j]['full']%360
        if j not in D.suunta: full=D.kayra[j]['th']%360; w_=np.nonzero(w)[0]; lo[w_]=luku(z60(W0,Xa[w_]),full[I[w_]-y.start]); m=lo[w_].mean(); o_=(lo[w_]>0).mean()
        if pj>.85 and m>.5 and o_>.6: F[y]=full; P2[y]=.99; st['samaa']+=1
        elif pj>.85 and m<-.5: P2[y]=.5; st['eri']+=1; eri.append((meta[j]['peli'],meta[j]['h'],round(float(pj),3),round(float(m),1),round(float(o_),2)))
        elif pj<=.85 and abs(m)>1.5 and max(o_,1-o_)>=.9: F[y]=(full+180*(m<0))%360; P2[y]=.98; st['verkko']+=1
        else: P2[y]=.5; st['epaselva']+=1
    print('kaukopään yhteispäätös',st,eri[:12],flush=True); pickle.dump(dict(F=F,P2=P2,st=st,eri=eri,W0=W0),open('/tmp/suunta2_merk.pkl','wb'))
    # c) lopullinen opetus: satunnaisesti muunnellut kuvat (peilaus, siirto, koko, sumennus, värit, valoisuus, jalka/käsivarsi/harja päälle)
    k=np.nonzero(hyva&(P2>.9))[0]; w=tasapaino(F[k],near[k]*2+tur[k]); nK=int(sys.argv[-1]) if sys.argv[-1].isdigit() else 120000; val=k[rng.choice(len(k),nK,p=w/w.sum())]; E_=np.load('paketti3/data/ei_kivi.npz') if __import__('os').path.exists('paketti3/data/ei_kivi.npz') else np.load('paketti6/data/ei_kivi.npz'); em=json.loads(bytes(E_['meta']).decode()); ea=np.r_[0,np.cumsum(E_['koot'].astype(np.int64))]; na=np.r_[0,np.cumsum([m['n'] for m in em])]; ej=E_['jpg']; tx=np.stack([cv2.imdecode(ej[ea[i]:ea[i+1]],1)[12:68,12:68] for m,s in zip(em,na) if m['y']==0 and m['peli'] not in EI for i in range(s,s+m['n'])][:4000]).astype(np.float32)
    lis=jax.jit(lambda k,x,a,t:(lambda o:(konv(o[0]),o[1],o[2]))(Q.lisaa(k,x,a,jnp.zeros(len(a)),t))); Xb=np.empty((nK,6272),np.float16); fb=np.empty(nK,np.float32); vb=np.empty(nK,np.float32)
    for s in range(0,nK,500):
        j=val[s:s+500]; u=lis(jax.random.PRNGKey(s),jnp.asarray(kuvat(ix[j])),jnp.asarray(F[j],jnp.float32),jnp.asarray(tx[rng.integers(0,len(tx),len(j))])); Xb[s:s+500]=np.asarray(u[0]); fb[s:s+500]=np.asarray(u[1])%360; vb[s:s+500]=np.asarray(u[2])
        if s%20000==0: print('muunnellut',s,round(time.time()-t0),flush=True)
    W=paa(Xb,fb,P2[val],vb,np.ones(nK),6000,H=192,pud=.6); np.savez('suunta_paa.npz',**W); print('VALMIS',round(time.time()-t0),flush=True)
