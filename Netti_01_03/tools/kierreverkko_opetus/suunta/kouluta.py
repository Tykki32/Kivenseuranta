"""Kierreverkon opetus näytönohjaimella (JAX).  python3 kouluta.py --data KANSIO --ulos KANSIO --nimi pieni --koko pieni --alku z4.npz --tunnit 1
Vuorotellen: (1) merkinnät kuville nykyisellä verkolla ja hidastumismallilla, (2) verkon opetus yksittäisillä kuvilla, (3) hidastumismallin vakiot uudelleen.
Jokaisen kierroksen jälkeen tila tallennetaan --ulos-kansioon; sama komento jatkaa keskeytyneestä kohdasta."""
import os; os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION','.94')
import argparse,json,time,pickle,sys,numpy as np
from concurrent.futures import ThreadPoolExecutor
a_=argparse.ArgumentParser(); G=a_.add_argument
G('--data');G('--ulos');G('--nimi');G('--koko',default='iso');G('--alku',default='');G('--tunnit',type=float,default=1.);G('--kierroksia',type=int,default=8);G('--B',type=int,default=256);G('--lr',type=float,default=0.);G('--siemen',type=int,default=1);G('--kaikki',action='store_true');G('--koe',type=int,default=0);G('--pelit',default='');G('--nyky',default='nykyinen.npz');G('--lukija',default='');G('--ihmisia',type=float,default=0.);G('--harja',type=float,default=.06);G('--varit',type=float,default=.45);G('--kasia',type=float,default=.12);G('--peitto',type=float,default=.2);G('--suunta',type=float,default=.5)
C_=a_.parse_args(); os.makedirs(C_.ulos,exist_ok=True); LOKI=open(f'{C_.ulos}/{C_.nimi}_loki.txt','a')
def loki(*x): s=time.strftime('%H:%M:%S ')+' '.join(map(str,x)); print(s,flush=True); LOKI.write(s+'\n'); LOKI.flush()
import jax,jax.numpy as jnp,cv2,merkinnat as M,laki
VALINTA=['09','09_b','Turku_THeE','Turku_THeE_b']; TESTI=['02','06','Turku_jwS','Turku_v2_Nru4oxJjcR4','Turku_v2_mlPgS6GWABg']      # eivät koskaan mukana opetuksessa (paitsi --kaikki)
SIVUUN=['Turku_v2_jwE8dAViw2s']      # sama peli kuin testipeli jwS (koko peli): mukana vain --kaikki-ajossa, jossa jwS jää pois
KN=("c1a","c1b","c2a","c2b","c3a","c3b"); KOOT=dict(pieni=(16,16,32,32,64,64,128),iso=(32,32,64,64,128,128,256)); K=76
# ---- kuvat ----
def lue():
    X=np.load(f'{C_.data}/indeksi.npz'); meta=json.loads(bytes(X['meta']).decode()); al=X['alku']; raaka=np.memmap(f'{C_.data}/kuvat.bin',np.uint8,'r'); N=len(al)-1
    if C_.pelit:                                                  # vain osa peleistä (toimivuuskoe)
        ps=C_.pelit.split(','); a=np.r_[0,np.cumsum([m['n'] for m in meta])]; ix=np.concatenate([np.arange(a[i],a[i+1]) for i,m in enumerate(meta) if m['peli'] in ps]); meta=[m for m in meta if m['peli'] in ps]
    else: ix=np.arange(N)
    h=np.load(f'{C_.data}/ihmisen_kulmat.npz'); ih=np.stack([np.pad(x,((10,10),(10,10),(0,0)),mode='edge') for x in h['tiles']]); n=len(ix); E_=np.load(f'{C_.data}/ei_kivi.npz'); em=json.loads(bytes(E_['meta']).decode()); ea=np.r_[0,np.cumsum(E_['koot'].astype(np.int64))]; ej=E_['jpg']; ek=np.stack([cv2.imdecode(ej[ea[i]:ea[i+1]],cv2.IMREAD_COLOR)[2:78,2:78] for i in range(len(ea)-1)]); dev=jnp.zeros((n+len(ih)+len(ek),K,K,3),jnp.uint8); aseta=jax.jit(lambda d,x,i:jax.lax.dynamic_update_slice(d,x,(i,0,0,0)),donate_argnums=0); t0=time.time(); o=(80-K)//2; E=8192
    def pura(i): return cv2.imdecode(raaka[al[i]:al[i+1]],cv2.IMREAD_COLOR)[o:o+K,o:o+K]
    with ThreadPoolExecutor(max(2,os.cpu_count() or 2)) as ex:
        for s in range(0,n,E): dev=aseta(dev,jnp.asarray(np.stack(list(ex.map(pura,ix[s:s+E],chunksize=64)))),s)
    dev=aseta(dev,jnp.asarray(ih),n); dev=aseta(dev,jnp.asarray(ek),n+len(ih)); dev.block_until_ready(); loki(f'kuvia {n} + ihmisen merkitsemiä {len(ih)} + ei kivi / vaikea kivi {len(ek)}, purku {time.time()-t0:.0f} s, muistissa {dev.nbytes/1e9:.1f} Gt, laite {jax.devices()[0].device_kind}')
    return M.Aineisto(meta,X['t'][ix],X['Y'][ix],X['v'][ix]),dev,h['kulma'].astype(np.float32)%180,em
# ---- verkko: sama rakenne kuin ohjelmassa, 'iso' = kaksinkertaiset leveydet ----
def alusta(koko,s):
    w=KOOT[koko]; r=np.random.default_rng(s); P={}; c=3
    for n,k in zip(KN,w): P[n+'/w']=r.normal(0,np.sqrt(2/(9*c)),(3,3,c,k)); P[n+'/b']=np.zeros(k); c=k
    P['d1/w']=r.normal(0,np.sqrt(2/(49*c)),(49*c,w[6])); P['d1/b']=np.zeros(w[6]); P['d2/w']=r.normal(0,.01,(w[6],60)); P['d2/b']=np.zeros(60); P['k/w']=np.zeros(w[6]); P['k/b']=np.zeros(()); P['h/w']=np.zeros(w[6]); P['h/b']=np.zeros(()); P['s/w']=np.zeros((w[6],60)); P['s/b']=np.zeros(60); return {k:jnp.asarray(v,jnp.float32) for k,v in P.items()}
def eteen(P,x,avain=None,pudota=0.,tarkkuus=jnp.float32,suunta=False):
    P={k:w.astype(tarkkuus) for k,w in P.items()}; x=x.astype(tarkkuus); f=lambda z:z.astype(jnp.float32)
    for n in KN:
        x=jax.nn.relu(jax.lax.conv_general_dilated(x,P[n+'/w'],(1,1),'SAME',dimension_numbers=('NHWC','HWIO','NHWC'))+P[n+'/b'])
        if n.endswith('b'): x=jax.lax.reduce_window(x,-jnp.inf,jax.lax.max,(1,2,2,1),(1,2,2,1),'VALID')
    x=jax.nn.relu(x.reshape(x.shape[0],-1)@P['d1/w']+P['d1/b'])
    if avain is not None and pudota>0: x=x*jax.random.bernoulli(avain,1-pudota,x.shape)/(1-pudota)
    o=(f(x@P['d2/w']+P['d2/b']),f(x@P['k/w']+P['k/b']),f(x@P['h/w']+P['h/b']))
    return o+(f(x@P['s/w']+P['s/b']),) if suunta else o          # 60 kulmaa; kivi (> 0) / ei kivi (< 0); käsi kahvalla (> 0) / irti (< 0)
@jax.jit
def _enn(P,x):
    x=x.astype(jnp.float32)/255-.5; (l1,k1,h1),(l2,k2,h2)=eteen(P,x),eteen(P,x[:,:,::-1]); l=(jax.nn.log_softmax(l1)+jax.nn.log_softmax(l2)[:,(-jnp.arange(60))%60])/2; return jax.nn.softmax(l).astype(jnp.float16),(k1+k2)/2,(h1+h2)/2
_pala=jax.jit(lambda d,i:jax.lax.dynamic_slice(d,(i,10,10,0),(1024,56,56,3)))
def ennusta(P,dev,a,b):
    """kuvat a..b: kulmajakauma (n, 60), kivi-luku (n,) ja käsi-luku (n,)"""
    o=np.empty((b-a,60),np.float32); z=np.empty(b-a,np.float32); h=np.empty(b-a,np.float32); assert b-a>=1024
    for s in range(a,b,1024): i=min(s,b-1024); q=_enn(P,_pala(dev,i)); o[i-a:i-a+1024]=np.asarray(q[0]); z[i-a:i-a+1024]=np.asarray(q[1]); h[i-a:i-a+1024]=np.asarray(q[2])
    return o,z,h
# ---- kahvan suunta: s[k] > 0 = kahva on kulmassa 3k (0...177°), s[k] < 0 = kulmassa 3k + 180°. Peilikuvassa täysi kulma a -> 180 - a: lokero k -> 60 - k samalla etumerkillä, lokero 0 vaihtaa merkkiä
SM=jnp.ones(60).at[0].set(-1.); PK=(-jnp.arange(60))%60
@jax.jit
def _suu(P,x):
    x=x.astype(jnp.float32)/255-.5; a,b=eteen(P,x,suunta=True),eteen(P,x[:,:,::-1],suunta=True); l=jax.nn.softmax((jax.nn.log_softmax(a[0])+jax.nn.log_softmax(b[0])[:,PK])/2); return l.astype(jnp.float16),((a[3]+b[3][:,PK]*SM)/2).astype(jnp.float16)
def ennusta_suunta(P,dev,a,b):
    p=np.empty((b-a,60),np.float32); q=np.empty((b-a,60),np.float32)
    for s in range(a,b,1024): i=min(s,b-1024); o=_suu(P,_pala(dev,i)); p[i-a:i-a+1024]=np.asarray(o[0]); q[i-a:i-a+1024]=np.asarray(o[1])
    return p,q
def suuntaluku(p,q,F):
    """log-suhde sille, että kahva on täydessä kulmassa F eikä F + 180°"""
    m=np.cos(np.radians(np.arange(60)*3.-np.asarray(F)[:,None]))>0; w=p*np.exp(-.5*(((np.arange(60)*3.-np.asarray(F)[:,None]+90)%180-90)/12)**2)+1e-9; return (w*np.where(m,q,-q)).sum(1)/w.sum(1)
# ---- keinotekoinen peitto: jalka tai käsivarsi kahvan päälle. Oikea kulma tiedetään, joten näkyvyyttä ei tarvitse kenenkään arvioida: lasketaan, kuinka iso osa kahvasta jäi peittoon ----
IHO=jnp.array([[150.,175,222],[120,150,205],[95,120,175],[60,78,120]]); KANG=jnp.array([[22.,22,24],[35,32,32],[60,42,32],[95,60,35],[125,122,120],[40,40,150],[205,205,208],[60,150,190],[150,95,50]])
def kahva(a,cx,cy):
    """kahvan paikka kuvassa (24 x 8 pistettä kulmassa a kiven keskikohdalla)"""
    e=lambda z:z[:,None,None]; g=jnp.arange(56.); X,Y=g[None,None],g[None,:,None]; th=jnp.radians(a); u_,v_=(X-e(cx))*e(jnp.cos(th))-(Y-e(cy))*e(jnp.sin(th)),(X-e(cx))*e(jnp.sin(th))+(Y-e(cy))*e(jnp.cos(th)); return ((abs(u_)<12)&(abs(v_)<4)).astype(jnp.float32)
def nakyvissa(ka,p): return 1-(ka*p).sum((1,2))/ka.sum((1,2))          # p = peiton läpinäkymättömyys pisteittäin
def peitto(k,x,a,cx,cy,tex,kay):
    """x (B,56,56,3) 0...255, a = kahvan kulma, (cx, cy) = kiven keskikohta kuvassa, tex = muista kuvista otettu pinta (ei kivi -aineisto), kay = missä kuvissa peitto on. -> kuva ja kahvasta näkyvissä oleva osuus"""
    B=x.shape[0]; q=jax.random.split(k,24); U=lambda i,l,h:jax.random.uniform(q[i],(B,),minval=l,maxval=h); N=lambda i:jax.random.normal(q[i],(B,)); g=jnp.arange(56.); X,Y=g[None,None],g[None,:,None]; e=lambda z:z[:,None,None]
    jalka=U(0,0.,1.)<.55; y1=jnp.where(jalka,U(1,14.,74.),cy+7*N(1)); x1=jnp.where(jalka,cx+15*N(2),cx+6*N(2)); puoli=jnp.where(U(3,0.,1.)<.5,-1.,1.); x0=jnp.where(jalka,x1+10*N(4),cx+puoli*U(4,0.,46.)); y0=jnp.where(jalka,-12.,jnp.where(abs(x0-cx)>30,cy-U(5,0.,34.),-12.))      # jalka tulee ylhäältä, käsivarsi ylhäältä tai sivulta ja päättyy kahvan tienoille
    w0=jnp.where(jalka,U(6,8.,17.),U(6,4.,8.5)); w1=w0*jnp.where(jalka,U(7,.6,.95),U(7,.55,.95)); dx,dy=x1-x0,y1-y0; l2=dx**2+dy**2+1e-3; t=jnp.clip(((X-e(x0))*e(dx)+(Y-e(y0))*e(dy))/e(l2),0,1); px,py=X-e(x0)-t*e(dx),Y-e(y0)-t*e(dy); d=jnp.sqrt(px**2+py**2+1e-6); w=e(w0)+(e(w1)-e(w0))*t; jy=e(U(8,.5,2.5)); m=jax.nn.sigmoid(jy*(w-d))
    rx,ry=jnp.where(jalka,U(9,10.,17.),U(9,4.5,9.)),jnp.where(jalka,U(10,5.,9.),U(10,4.5,9.)); bx,by=x1+jnp.where(jalka,4*N(11),0.),y1; r=jnp.sqrt(((X-e(bx))/e(rx))**2+((Y-e(by))/e(ry))**2+1e-6); b=jax.nn.sigmoid(jy*(1-r)*e(jnp.minimum(rx,ry)))
    c1,c2=KANG[jax.random.randint(q[12],(B,),0,9)],IHO[jax.random.randint(q[13],(B,),0,4)]; paljas=(U(14,0.,1.)<.35)&~jalka; c0=jnp.where(paljas[:,None],c2,c1); cb=jnp.where(jalka[:,None],KANG[jax.random.randint(q[15],(B,),0,9)],c2); val=1-e(U(16,.1,.5))*jnp.clip(d/w,0,1)**2+e(U(17,0.,.15))*jnp.sin(t*e(U(18,4.,26.))+X*e(U(19,-.3,.3)))      # pyöreä varjostus ja laskokset
    pinta=(U(20,0.,1.)<.35)[:,None,None,None]; A_=jnp.where(pinta,tex,c0[:,None,None]*val[...,None]); B_=jnp.where(pinta,tex,cb[:,None,None]*(1.05-.25*jnp.clip(r,0,1)**2)[...,None]); h=e(kay.astype(jnp.float32)); m,b=m*h,b*h; y=x*(1-m[...,None])+A_*m[...,None]; y=y*(1-b[...,None])+B_*b[...,None]; p=1-(1-m)*(1-b)
    return jnp.clip(y,0,255),nakyvissa(kahva(a,cx,cy),p)
def naytto(s): z=jnp.clip((s-.08)/.25,0,1); return z*z*(3-2*z)          # näkyvä osuus -> kulman tavoite: alle 8 % näkyy = "en näe", yli kolmannes näkyy = oikea kulma täydellä painolla; välissä verkko oppii itse, kuinka varma voi olla
# ---- lisäykset: siirto, koko, peilaus, sumennus, valo, harja/jalka kahvan päällä, kohina. Kuvaa EI kierretä. ----
def lisaa(k,x,a,ek,tex):
    k,k2=jax.random.split(k); return _lisaa(k,k2,x,a,ek,tex)
def _lisaa(k,k2,x,a,ek,tex):
    """ek = 1: 'ei kivi' -aineiston kuva (isommat siirrot ja puolelle värin arvonta, ettei pelkkä väri ratkaise)"""
    B=x.shape[0]; k=jax.random.split(k,20); n=lambda i,s=():jax.random.normal(k[i],(B,)+s); u=lambda i,s=():jax.random.uniform(k[i],(B,)+s); i56=jnp.arange(56.); c=(K-1)/2
    sc=jnp.exp(.05*n(0)); dx=jnp.clip(1.8*(1+ek)*n(1),-10,10); dy=jnp.clip(2.4*(1+ek)*n(2),-10,10)
    def naytteet(d):
        s=(i56[None]-27.5-d[:,None])/sc[:,None]+c; f=jnp.floor(s); w=s-f; r=lambda j:jnp.where(j<0,-j-1,jnp.where(j>=K,2*K-1-j,j)).astype(jnp.int32); h=lambda j:jax.nn.one_hot(r(j),K,dtype=jnp.float32); return h(f)*(1-w)[...,None]+h(f+1)*w[...,None]
    Wx,Wy=naytteet(dx),naytteet(dy); pe=u(3)<.5; Wx=jnp.where(pe[:,None,None],Wx[:,::-1],Wx); a=jnp.where(pe,180.-a,a)
    e=i56[:,None]-i56[None]; su=u(4)<.25; ga=u(5)<.5; sg=.4+.7*u(6); kb=2+jnp.floor(3*u(7)); I=jnp.eye(56)
    g=jnp.exp(-.5*(e[None]/sg[:,None,None])**2)*(abs(e)[None]<=3); lo=jnp.floor(kb/2)[:,None,None]; b=((-e[None]>=-lo)&(-e[None]<=kb[:,None,None]-1-lo)).astype(jnp.float32); nm=lambda q:q/q.sum(-1,keepdims=True)
    By=jnp.where((su&ga)[:,None,None],nm(g),jnp.where((su&~ga)[:,None,None],nm(b),I)); Bx=jnp.where((su&ga)[:,None,None],nm(g),I)
    x=jnp.einsum('bij,bjkc->bikc',By@Wy,x.astype(jnp.float32)); x=jnp.einsum('bikc,blk->bilc',x,Bx@Wx)
    yq=jnp.array([[.114,.587,.299],[-.322,-.274,.596],[.312,-.523,.211]]).T; ta=2*jnp.pi*u(18); kyl=jnp.where(jax.random.uniform(jax.random.fold_in(k2,11),(B,))<.3,0.,.3+.9*u(19));          # 30 %: harmaasävy
    z=x@yq; co,si=(kyl*jnp.cos(ta))[:,None,None],(kyl*jnp.sin(ta))[:,None,None]; z=jnp.stack([z[...,0],z[...,1]*co-z[...,2]*si,z[...,1]*si+z[...,2]*co],-1); k3=jax.random.split(jax.random.fold_in(k2,7),4); u3=lambda i:jax.random.uniform(k3[i],(B,)); arvo=jnp.where(ek>0,n(10,(3,))[:,0]>0,u3(0)<C_.varit); x=jnp.where(arvo[:,None,None,None],jnp.clip(z@jnp.linalg.inv(yq),0,255),x)
    x=jnp.clip(x*jnp.where(u3(1)<.3,jnp.exp(-.75+1.1*u3(2)),1.)[:,None,None,None],0,255)      # 30 %: selvästi tummempi tai vaaleampi kuva (0,47-1,42)
    x=(x-128)*jnp.exp(.15*n(8))[:,None,None,None]+128+12*n(9)[:,None,None,None]+6*n(10,(3,))[:,None,None]
    p1=56*u(11,(2,)); an=jnp.pi*u(12); lev=2+jnp.floor(7*u(13)); vari=jnp.array([[20.,20,20],[170,170,175],[120,140,200]])[jax.random.randint(k[14],(B,),0,3)]
    et=abs((i56[None,None]-p1[:,0,None,None])*jnp.sin(an)[:,None,None]-(i56[None,:,None]-p1[:,1,None,None])*jnp.cos(an)[:,None,None]); m=(et<lev[:,None,None]/2)&(u(15)<.15)[:,None,None]; x=jnp.where(m[...,None],vari[:,None,None],x)
    # harjan pää kahvan päällä: tavoite sen mukaan, kuinka iso osa kahvasta jää näkyviin (sama sääntö kuin jaloilla ja käsivarsilla)
    q=jax.random.split(k2,14); U=lambda i,a_,b_:jax.random.uniform(q[i],(B,),minval=a_,maxval=b_); ha=(U(0,0.,1.)<C_.harja)&(ek<.5); fi=U(1,0.,jnp.pi); X0,Y0=i56[None,None]-27.5-3*jax.random.normal(q[2],(B,))[:,None,None],i56[None,:,None]-27.5-3*jax.random.normal(q[3],(B,))[:,None,None]
    pi_,le=U(4,26.,38.)[:,None,None]/2,U(5,12.,19.)[:,None,None]/2; cu,su_=jnp.cos(fi)[:,None,None],jnp.sin(fi)[:,None,None]; uu,ww=X0*cu+Y0*su_,-X0*su_+Y0*cu; jyrk=U(12,.6,3.)[:,None,None]; pe_=lambda d:jax.nn.sigmoid(jyrk*d); paa=pe_(pi_-abs(uu))*pe_(le-abs(ww))
    VR=jnp.array([[228.,228,232],[200,200,205],[190,170,215],[70,120,175],[35,35,38],[150,95,50],[120,120,125]]); c1,c2=VR[jax.random.randint(q[6],(B,),0,7)],VR[jax.random.randint(q[7],(B,),0,7)]; jako=pe_(ww-U(8,-.5,.5)[:,None,None]*le)[...,None]; hv=c1[:,None,None]*(1-jako)+c2[:,None,None]*jako; hv=hv+U(13,0.,9.)[:,None,None,None]*jnp.sin(uu*U(9,.5,1.6)[:,None,None])[...,None]
    sf=U(10,-.7,.7)[:,None,None]; sv=pe_(U(11,1.,2.2)[:,None,None]-abs(X0*jnp.cos(sf)+Y0*jnp.sin(sf)))*pe_(X0*jnp.sin(sf)-Y0*jnp.cos(sf)); h1=ha[:,None,None]
    x=jnp.where((h1)[...,None],x*(1-sv[...,None])+c2[:,None,None]*.7*sv[...,None],x); x=jnp.where(h1[...,None],x*(1-paa[...,None])+hv*paa[...,None],x)
    k4=jax.random.split(jax.random.fold_in(k2,23),2); pk_=(jax.random.uniform(k4[0],(B,))<C_.peitto)&(ek<.5)&~ha; cx,cy=27.5+jnp.where(pe,-1.,1.)*dx,27.5+dy; x,nos=peitto(k4[1],x,a,cx,cy,tex,pk_); nos=jnp.where(ha,nakyvissa(kahva(a,cx,cy),1-(1-paa)*(1-sv)),nos)
    x=x+(5*u(16))[:,None,None,None]*jax.random.normal(k[17],x.shape); return jnp.clip(x,0,255)/255-.5,a,naytto(nos),(1.-ha)*(1.-pk_),1.-pk_
def tavoitejakauma(a,r,s):
    d=jnp.radians(2*(jnp.arange(60)*3.-a[:,None])); l=(jnp.cos(d)-1)/(4*jnp.radians(s)[:,None]**2); return r[:,None]*jax.nn.softmax(l)+(1-r[:,None])/60
WD=1e-3; KP=.3; KH=.3
def tee_askeleet(pudota,Bn,Bq,Be,n,ei,va,tarkkuus=jnp.float32):
    ei,va=jnp.asarray(ei),jnp.asarray(va); Bk=2*Be; Bm=Bn+Bq; ekm=jnp.r_[jnp.zeros(Bm),jnp.ones(Bk)]; yk=jnp.r_[jnp.ones(Bm),jnp.zeros(Be),jnp.ones(Be)]; pk=jnp.r_[jnp.full(Bm,.25/Bm),jnp.full(Be,.5/Be),jnp.full(Be,.25/Be)]; pa=jnp.r_[jnp.ones(Bn),jnp.full(Bq,.25),jnp.full(Be,.25),jnp.zeros(Be)]; pa=pa/pa.sum(); ph=jnp.r_[jnp.zeros(Bn),jnp.full(Bq,1./Bq),jnp.zeros(Bk)]
    def yksi(T,x):
        P,mt,vt,ema,k=T; av,lr,dev,cdf,A,R,HK,cdq,KP_,SG,KV,PB=x; k1,k2,k3,k4,k5,k6,k7,k8=jax.random.split(av,8); i=jnp.minimum(jnp.searchsorted(cdf,jax.random.uniform(k1,(Bn,))),n-1); j=jnp.minimum(jnp.searchsorted(cdq,jax.random.uniform(k2,(Bq,))),n-1); e1=ei[jax.random.randint(k5,(Be,),0,len(ei))]; e2=va[jax.random.randint(k6,(Be,),0,len(va))]; ix=jnp.r_[i,j,e1,e2]
        tex=dev[ei[jax.random.randint(k7,(Bm+Bk,),0,len(ei))]][:,10:66,10:66].astype(jnp.float32); tex=jnp.where(jax.random.uniform(k8,(Bm+Bk,))[:,None,None,None]<.5,tex,tex[:,:,::-1]); X,a,nk,nh,nkivi=lisaa(k3,dev[ix],A[ix],ekm,tex); yk_=jnp.where(ekm>0,yk,KV[ix]); y=tavoitejakauma(a,R[ix]*nk,jnp.where(ekm>0,4.,SG[ix]))      # ei kivi: kulmasta "en näe"; vaikea kivi: vain kivi / ei kivi -oppi
        pb=jnp.where(ekm>0,.5,PB[ix]); ws=(2*pb-1)**2*jnp.clip(R[ix]/.94,0,1)*jnp.where(ph>0,.25,1.)/Bm; yt=tavoitejakauma(a,jnp.ones(Bm+Bk),jnp.full(Bm+Bk,4.)); ero=jnp.cos(jnp.radians(jnp.arange(60)*3.-a[:,None])); ps_=.5+(pb-.5)*nk; qs=jnp.where(ero>0,ps_[:,None],1-ps_[:,None])      # peitetty kahva: suunnasta "en tiedä"
        def tappio(P):
            z,q,hq,sq=eteen(P,X,k4,pudota,tarkkuus,True); hy=jnp.clip(HK[ix],0,1); bce=lambda o,t_:jnp.maximum(o,0)-o*t_+jnp.log1p(jnp.exp(-abs(o))); return -(pa*jnp.where(ph>0,KP_[ix],1.)*(y*jax.nn.log_softmax(z)).sum(1)).sum()+KP*(pk*nkivi*bce(q,yk_)).sum()+KH*(ph*nh*bce(hq,hy)).sum()+C_.suunta*(ws*(yt*bce(sq,qs)).sum(1)).sum()
        l,g=jax.value_and_grad(tappio)(P)
        gn=jnp.sqrt(sum((v**2).sum() for v in g.values())); sk=jnp.minimum(1.,1/(gn+1e-9)); k=k+1; b1,b2=.9,.999
        mt={q:b1*mt[q]+(1-b1)*g[q]*sk for q in P}; vt={q:b2*vt[q]+(1-b2)*(g[q]*sk)**2 for q in P}
        P={q:P[q]-lr*(mt[q]/(1-b1**k)/(jnp.sqrt(vt[q]/(1-b2**k))+1e-8)+WD*P[q]) for q in P}; d=jnp.minimum(.9995,(1+k)/(10+k)); ema={q:d*ema[q]+(1-d)*P[q] for q in P}; return (P,mt,vt,ema,k),l
    @jax.jit
    def pala(T,av,lrs,dev,cdf,A,R,HK,cdq,KP_,SG,KV,PB):
        return jax.lax.scan(lambda t,x:yksi(t,(x[0],x[1],dev,cdf,A,R,HK,cdq,KP_,SG,KV,PB)),T,(jax.random.split(av,len(lrs)),lrs))
    if jax.devices()[0].platform!='cpu' or os.environ.get('PAKOTA_SCAN'): return pala
    y1=jax.jit(lambda T,a,l,dev,cdf,A,R,HK,cdq,KP_,SG,KV,PB:yksi(T,(a,l,dev,cdf,A,R,HK,cdq,KP_,SG,KV,PB)))
    def silmukka(T,av,lrs,dev,cdf,A,R,HK,cdq,KP_,SG,KV,PB):                        # prosessorilla scan on hidas
        o=[]
        for a,l in zip(jax.random.split(av,len(lrs)),lrs): T,q=y1(T,a,l,dev,cdf,A,R,HK,cdq,KP_,SG,KV,PB); o.append(q)
        return T,jnp.stack(o)
    return silmukka
EI_NAY=[('Turku_THeE_b','313'),('Turku_THeE_b','125'),('Turku_THeE_b','307'),('Turku_THeE','175'),('Turku_THeE','287'),('Turku_THeE','371')]      # käyttäjän arvio: käsivarsi peittää kahvan heiton alussa
NAKYY=[('06','434'),('06','43'),('02','450'),('Turku_jwS','1134'),('Turku_jwS','80'),('Turku_v2_Nru4oxJjcR4','54'),('Turku_v2_Nru4oxJjcR4','32'),('Turku_jwS','29'),('02','208')]      # kahva näkyy, vaikka käsi on siinä
RAJA=.7
def main():
    np.random.seed(0); D,dev,ihk,em=lue(); n=len(D.t); ea=n+len(ihk)+np.r_[0,np.cumsum([m['n'] for m in em])]; nimi_=lambda p:next((q for q in (p,'Turku_v2_'+p[6:],'Turku_'+p) if q in {m['peli'] for m in D.meta}),p); PID=set(VALINTA+TESTI+SIVUUN); SIV=set() if C_.kaikki else PID; pel=list(dict.fromkeys(m['peli'] for m in D.meta)); val=[p for p in VALINTA if p in pel]; tes=[p for p in TESTI if p in pel]; ope=[p for p in pel if (p!='Turku_jwS' if C_.kaikki else p not in VALINTA+TESTI+SIVUUN)]
    def lp(f):
        f=f if os.path.exists(f) else f'{C_.data}/{f}'; q={k:jnp.asarray(v,jnp.float32) for k,v in np.load(f).items() if '/' in k}
        for a in 'kh':
            if a+'/w' not in q: q.update({a+'/w':jnp.zeros(q['d1/b'].shape),a+'/b':jnp.zeros(())})
        if 's/w' not in q: q.update({'s/w':jnp.zeros((q['d1/b'].shape[0],60)),'s/b':jnp.zeros(60)})
        return q
    eop=[i for i,m in enumerate(em) if nimi_(m['peli']) not in SIV]; esi=[i for i,m in enumerate(em) if nimi_(m['peli']) in PID]; kuv=lambda S,y:np.concatenate([np.arange(ea[i],ea[i+1]) for i in S if em[i]['y']==y]).astype(np.int32); EI,VA=kuv(eop,0),kuv(eop,1); L=lambda x:(float(np.exp(x[0])),float(x[1]),float(x[2])); rng=np.random.default_rng(C_.siemen)
    # lukijat pysyvät samoina koko ajon: merkinnät eivät riipu opetettavasta verkosta
    t0=time.time(); NY=lp(C_.nyky); p_ny,z_ny,h_ny=ennusta(NY,dev,0,n); p_va=ennusta(lp('varovainen.npz'),dev,0,n)[0]; sama_=C_.lukija in('',C_.nyky); p_lu=p_ny if sama_ else ennusta(lp(C_.lukija),dev,0,n)[0]; loki(f'lukijat {time.time()-t0:.0f} s')
    Ov,Ot,Oo=D.parit(val),D.parit(tes),D.parit(ope); loki('pelejä: opetus',len(ope),'valinta',len(val),'testi',len(tes),'| heittoja molemmista päistä: opetus',len(Oo),'valinta',len(Ov),'testi',len(Ot))
    x0=laki.ALKU.copy(); x=M.paivita_laki(D,Oo,p_lu,x0,rng) if len(Oo)>=30 else x0; loki(f'hidastumismalli C {np.exp(x[0]):.3f} p {x[1]:.3f} q {x[2]:.3f}')
    # lukittu vertailu: samat käyrät ja kierteen alut kaikille verkoille, vain pelit jotka eivät ole opetuksessa
    Av,Rv,prv,Tv,Kv,Sv,vapaa,NKv=M.merkitse(D,val+tes,p_lu,p_va,L(x),p_ny); IRV=dict(D.irti); sarja=np.concatenate([np.full(m['n'],i) for i,m in enumerate(D.meta)]); onv=np.isin(sarja,[i for i,m in enumerate(D.meta) if m['peli'] in val]); selkea=vapaa&(NKv>.97); vaikeat=vapaa&(NKv<=.5)
    AF,PBv,TS=M.suunnat(D,val+tes,Av,L(x)); SUv=dict(D.suunta); loki(f'kahvan suunta (vertailupelit): heittopää {TS["lahi"]}, kaukopää lukittu mallilla {TS["lukittu"]}, joista varmoja {TS["varmoja"]} | kiertymän hajonta {TS.get("hajonta",0):.0f}°, yllätyksiä {TS.get("yllatyksia",0):.0%}')
    def alku(H): return np.concatenate([(D.t[D.vali(i)]<m['ti']-.8) if m['paa']=='n' and (m['peli'],str(m['h'])) in H else np.zeros(m['n'],bool) for i,m in enumerate(D.meta)])
    EN,NA=alku(EI_NAY),alku(NAKYY); hm=rng.permutation(np.nonzero(selkea)[0])[:4096]; Xh=np.asarray(dev[jnp.asarray(np.sort(hm))]); hm=np.sort(hm); gy=np.clip(Xh@np.array([.114,.587,.299]),0,255); devh=jnp.asarray(np.repeat(gy[...,None],3,3).astype(np.uint8)) if len(hm)>=1024 else None
    peh=pes=None
    if len(hm)>=1024:
        kk_=jax.random.split(jax.random.PRNGKey(77),16); O_=[]; cx_=np.full(len(hm),27.5,np.float32)
        for z_,kk in zip(np.array_split(np.arange(len(hm)),16),kk_):      # samat peitot joka verkolle
            tx=dev[jnp.asarray(EI[np.random.default_rng(int(z_[0])).integers(0,len(EI),len(z_))])][:,10:66,10:66].astype(jnp.float32); O_.append([np.asarray(o) for o in peitto(kk,jnp.asarray(Xh[z_][:,10:66,10:66]).astype(jnp.float32),jnp.asarray(Av[hm[z_]]),jnp.asarray(cx_[z_]),jnp.asarray(cx_[z_]),tx,jnp.ones(len(z_),bool))])
        pes=np.concatenate([o[1] for o in O_]); q_=Xh.copy(); q_[:,10:66,10:66]=np.concatenate([o[0] for o in O_]).round().astype(np.uint8); peh=jnp.asarray(q_)
    loki(f'lukittu vertailu: kuvia {int(vapaa.sum())} (kaikki, joiden oikea kulma tiedetään; niistä {int(vaikeat.sum())} sellaista, joissa kaikki vanhat verkot lukevat väärin), kierteen alku tiedossa {len(IRV)} heitossa')
    lahik=np.isin(sarja,[i for i,m in enumerate(D.meta) if m['paa']=='n'])
    def suuntamitta(nm,P,r):
        pp,qq=ennusta_suunta(P,dev,0,n); lo=suuntaluku(pp,qq,AF); mm=M.lukemat(pp)[1]>RAJA; o=dict()
        for k,w in(('heittopää',lahik),('kaukopää',~lahik)):
            m=vapaa&w&(PBv>.97)&mm
            if m.sum()<50: continue
            u,inv=np.unique(sarja[m],return_inverse=True); c=np.bincount(inv); ka=np.bincount(inv,lo[m])/c; o[k]=dict(kuvista=float((lo[m]>0).mean()),varmoista=float((lo[m]>0)[abs(lo[m])>2].mean()) if (abs(lo[m])>2).any() else 0.,varmoja=float((abs(lo[m])>2).mean()),heitoista=float((ka[c>=5]>0).mean()),heittoja=int((c>=5).sum()))
        # riippumaton tarkistus: verkon omat suunnat kummassakin päässä ja kiertymä mallista -> ero koko kierroksella
        E=[]
        for j,q_ in SUv.items():
            if D.meta[j]['paa']!='f' or 'pl' not in q_: continue
            i=D.heitot[(D.meta[j]['peli'],D.meta[j]['h'])]['n']; a_=[]
            for s_ in(i,j): zz=D.vali(s_); w=vapaa[zz]&mm[zz]; a_.append(lo[zz][w].mean() if w.sum()>=5 else 0.)
            if min(abs(a_[0]),abs(a_[1]))>.7: E.append((a_[0]>0)==(a_[1]>0) if q_['pl']>.97 else None)
        E=[x for x in E if x is not None]; o['paat']=(float(np.mean(E)),len(E)) if E else (0.,0); m=vapaa&onv&(PBv>.97); o['tappio']=float(np.logaddexp(0,-lo[m]).mean()) if m.any() else .7; r['suunta']=o
        loki(f'  {nm}: KAHVAN SUUNTA '+' | '.join(f'{k}: oikein {o[k]["kuvista"]:.1%} kuvista, {o[k]["heitoista"]:.1%} heitoista ({o[k]["heittoja"]}), varmoja {o[k]["varmoja"]:.0%} ja niistä oikein {o[k]["varmoista"]:.1%}' for k in('heittopää','kaukopää') if k in o)+f' | päät sopivat yhteen täydellä kierroksella {o["paat"][0]:.1%} ({o["paat"][1]} heittoa, arvaus 50 %) | tappio {o["tappio"]:.3f}'); return pp,qq
    def mittarit(nm,P,p,z,h):
        al,mm=M.lukemat(p); e=np.abs((al-Av+90)%180-90); sure=mm>RAJA; os_=M.osuma(p,Av)/M.osuma(M.huippu(np.zeros(1),5.),np.zeros(1))[0]; r={}
        for k,w in(('valinta',onv),('testi',~onv)):
            m=vapaa&w
            if m.sum()<100: continue
            r[k]=dict(lukupisteet=float(-np.log(.98*np.clip(os_[m],0,1)+.02).mean()),varmoja=float(sure[m].mean()),tyyp=float(np.median(e[m&sure])) if (m&sure).any() else 99.,pielessa=float((e[m&sure]>15).mean()) if (m&sure).any() else 1.)
            loki(f'  {nm}, {k}: lukupisteet {r[k]["lukupisteet"]:.4f} | varmoja {r[k]["varmoja"]:.1%}, tyypillinen virhe {r[k]["tyyp"]:.2f}°, yli 15° pielessä {r[k]["pielessa"]:.2%}')
        q=1/(1+np.exp(-np.clip(h,-30,30))) if h is not None else None; E=[];S=[]
        for i in (IRV if h is not None else ()):
            zz=D.vali(i); a,b=M.kasihetki(D.t[zz].astype(float),q[zz].astype(float)); E.append(a-IRV[i]); S.append(b)
        if len(E)>5: E=np.array(E); r['kasi']=dict(ero=float(np.nanmedian(E)),alle02=float(np.nanmean(abs(E)<.2)),hajonta=float(np.nanpercentile(E,90)-np.nanpercentile(E,10)),selitys=float(np.median(S)))
        r['ei_nay']=float(sure[EN].mean()) if EN.any() else -1.; r['nakyy']=float(sure[NA].mean()) if NA.any() else -1.
        if devh is not None: ph=ennusta(P,devh,0,len(hm))[0]; a2,m2=M.lukemat(ph); e2=np.abs((a2-Av[hm]+90)%180-90); r['harmaa']=dict(varmoja=float((m2>RAJA).mean()),pielessa=float((e2[m2>RAJA]>15).mean()) if (m2>RAJA).any() else 1.)
        if vaikeat.sum()>=30: r['vaikeat']=dict(n=int(vaikeat.sum()),varmoja=float(sure[vaikeat].mean()),pielessa=float((sure&(e>15))[vaikeat].mean()),oikein=float((sure&(e<=15))[vaikeat].mean())); loki(f'  {nm}: kuvat, joissa vanhat verkot lukevat väärin: varma ja oikein {r["vaikeat"]["oikein"]:.0%}, varma ja väärin {r["vaikeat"]["pielessa"]:.0%}')
        if 'valinta' in r:      # varmuus: kun verkko sanoo olevansa x % varma, kuinka usein se osuu alle 10,5 asteen päähän
            o_=e<10.5; ka_=[]; ece=0.; w=vapaa&(mm>.3)
            for lo,hi in((.3,.5),(.5,.7),(.7,.85),(.85,1.01)):
                b_=w&(mm>=lo)&(mm<hi); nb=int(b_.sum())
                if nb>30: ka_.append((lo,float(mm[b_].mean()),float(o_[b_].mean()),nb)); ece+=nb*abs(mm[b_].mean()-o_[b_].mean())
            r['varmuus']=dict(ero=float(ece/max(w.sum(),1)),lokerot=ka_); loki(f'  {nm}: varmuus -> oikeassa '+' | '.join(f'{x1:.0%} -> {x2:.0%} ({n_})' for _,x1,x2,n_ in ka_)+f' | ero keskimäärin {r["varmuus"]["ero"]:.1%}')
        if peh is not None:
            pp=ennusta(P,peh,0,len(hm))[0]; a3,m3=M.lukemat(pp); e3=np.abs((a3-Av[hm]+90)%180-90); os3=np.clip(M.osuma(pp,Av[hm])/M.osuma(M.huippu(np.zeros(1),5.),np.zeros(1))[0],0,1); on_=onv[hm]; r['peitto']=dict(lukupisteet=float(-np.log(.98*os3[on_]+.02).mean()),osat=[(nn,int(w.sum()),float((m3[w]>RAJA).mean()),float((e3[w&(m3>RAJA)]>15).sum()/max(w.sum(),1))) for nn,w in(('alle 10 % näkyy',pes<.1),('10-40 %',(pes>=.1)&(pes<.4)),('40-80 %',(pes>=.4)&(pes<.8)),('yli 80 %',pes>=.8)) if w.sum()])
            loki(f'  {nm}: jalka tai käsivarsi kahvan päällä (kahvasta näkyy: varmoja / varmoja ja yli 15° pielessä) '+' | '.join(f'{nn}: {x1:.0%} / {x2:.1%}' for nn,_,x1,x2 in r['peitto']['osat'])+f' | lukupisteet {r["peitto"]["lukupisteet"]:.3f}')
        k_=r.get('kasi',{}); g_=r.get('harmaa',{}); loki(f'  {nm}: '+(f'irrotus kädestä - kierteen alku: tyypillinen ero {k_["ero"]:+.2f} s, alle 0,2 s {k_["alle02"]:.0%}, 80 % heitoista {k_["hajonta"]:.2f} s välillä | ' if k_ else '')+f'kahva ei näy: varma {r["ei_nay"]:.0%} (vain tarkistus) | kahva näkyy kädessä: varma {r["nakyy"]:.0%} | harmaasävykuvat: varmoja {g_.get("varmoja",0):.0%}, pielessä {g_.get("pielessa",0):.1%}')
        a_={k:M.arvio(D,O,p,L(x)) for k,O in(('valinta',Ov),('testi',Ot)) if O}; r['paat']=a_; loki(f'  {nm}: päiden ero '+' | '.join(f'{k} tyypillinen {q_["tyyp"]:.2f} keskimäärin {q_["ka"]:.2f} °/s' for k,q_ in a_.items()))
        ze=ennusta(P,dev,n+len(ihk),n+len(ihk)+int(ea[-1]-ea[0]))[1]; m_=lambda i:ze[ea[i]-ea[0]:ea[i+1]-ea[0]].mean(); vai=np.array([m_(i) for i in esi if em[i]['y']==0]); vka=np.array([m_(i) for i in esi if em[i]['y']==1]); s_=set(VALINTA+TESTI); kv=np.array([z[D.vali(i)].mean() for i,q_ in enumerate(D.meta) if q_['peli'] in s_ and q_['varma'] and q_['kivi']])
        r['kivi']=dict(ei_kivi=[int((vai<-1).sum()),len(vai)],vaikea_hylatty=[int((vka<-1).sum()),len(vka)],varma_hylatty=[int((kv<-1).sum()),len(kv)]); loki(f'  {nm}: ei kivi -kohteita löytyi {r["kivi"]["ei_kivi"][0]}/{len(vai)}, oikeita kiviä hylätty väärin {int((vka<-1).sum())+int((kv<-1).sum())}/{len(vka)+len(kv)}'); return r
    r0=mittarit('nykyinen verkko',NY,p_ny,z_ny,h_ny); sama_ or mittarit('merkintöjen lukija',lp(C_.lukija),p_lu,z_ny,None)
    KIVI=np.concatenate([np.full(m['n'],float(bool(m['kivi']))) for m in D.meta])
    PAAT={}                                                       # kaukopään hyväksytyt suunnat: 1. kierroksella tyhjä (suunta opitaan vain heittopäästä)
    def merkinnat(pk,sv):
        """merkinnät ja otanta. pk = opetettavan verkon omat lukemat: niiden varmuus etenee irrotushetkestä taaksepäin käsivaiheeseen"""
        t1=time.time(); A,R,pr,tt,KA,SI,TI,_=M.merkitse(D,ope,p_lu,p_va,L(x),p_ny,pk); AS,PB,ts=M.suunnat(D,ope,A,L(x),None if sv is None else ((lambda zz,F:suuntaluku(sv[0][zz],sv[1][zz],F)),M.lukemat(sv[0])[1]>RAJA),PAAT); loki(f'  kahvan suunta: heittopää {ts["lahi"]} heittoa, kaukopää lukittu mallilla {ts["lukittu"]}, joista varmoja {ts["varmoja"]} | tällä kierroksella hyväksytty: malli ja verkko samaa mieltä {ts.get("samaa",0)}, vain verkko {ts["verkolta"]}; eri mieltä, pois {ts["ristissa"]} | kaukopäitä opetuksessa {len(PAAT)} | kuvista suunta opetetaan {(PB[pr>0]>.85).mean():.0%}:lla | kiertymän hajonta {ts.get("hajonta",0):.0f}°, yllätyksiä {ts.get("yllatyksia",0):.0%}'); loki(f'  merkinnät {time.time()-t1:.0f} s: kuvia {tt["kuvia"]}, sarjoja kaukopää {tt["kauko"]} heittopää {tt["lahi"]} (ilman kaukopäätä {tt.get("yksin",0)}, kierre tarkentui tyypillisesti {tt["tarkennus"]:.1f} °/s), ei kiveä {tt["eikivi"]}, hylätty {tt["hyl"]} | kierteen alku selvä {tt["taitteita"]} heitossa, tyypillisesti {tt["irtoaa"]:+.2f} s irrotusarviosta, käyrän alku tarkennettu {tt["alkuja"]} heittoon | pois: käyrä vinossa {tt["vinossa"]}, kulma epäselvä {tt["ristiriita"]} | oikea kulma tiedossa, vaikka vanhat verkot lukivat väärin: {tt["peitossa"]} | käsikuvia {tt["kasia"]}, varmuus edennyt niistä {tt["kasikulmia"]/max(tt["kasia"],1):.0%}:iin | törmäyksiä {tt["katkoja"]}')
        # käsierä: kuvat kierteen alun molemmin puolin (enintään 1,3 s ennen ja 1,0 s jälkeen), heitot tasapainossa, puolet kummaltakin puolelta
        prq=np.zeros(n)
        for i,tc in D.irti.items():
            if D.meta[i]['peli'] not in ope: continue
            zz=D.vali(i); d=D.t[zz]-tc; k=KA[zz]; a_=(k>=.5)&(d>-1.3); b_=(k>=0)&(k<.5)&(d<1.)
            if a_.sum()>=3 and b_.sum()>=3: w=np.zeros(len(d)); w[a_]=.5/a_.sum(); w[b_]=.5/b_.sum(); prq[zz]=w
        prq=prq/prq.sum() if prq.sum()>0 else pr; ne=int(ea[-1]-ea[0]); J=lambda a,f:jnp.asarray(np.r_[a,np.full(len(ihk)+ne,f)].astype(np.float32)); C_k=np.clip(R/.94,0,1)
        return (jnp.asarray(np.cumsum(pr).astype(np.float32)),J(AS,0),J(R,0),J(KA,-1),jnp.asarray(np.cumsum(prq).astype(np.float32)),J(np.where(KA>=.5,.3+.7*C_k,1.)*(pr>0),0),J(SI,4.),J(np.where(TI,1.,KIVI),0),J(PB,.5)),tt
    tila=f'{C_.ulos}/{C_.nimi}_tila.pkl'; P=alusta(C_.koko,C_.siemen); P.update(lp(C_.alku) if C_.alku else {}); nolla=lambda:{k:jnp.zeros_like(v) for k,v in P.items()}; T=(P,nolla(),nolla(),P,jnp.zeros((),jnp.float32)); alkuk=0; hist=[]; paras=None; askelia=0; tehty=0
    if os.path.exists(tila):
        s=pickle.load(open(tila,'rb')); T=jax.tree.map(jnp.asarray,s['T']); alkuk,hist,paras,askelia,tehty=s['k'],s['hist'],s['paras'],s['askelia'],s['tehty']; tark0=s.get('tark','f32'); PAAT.update(s.get('paat',{})); loki(f'jatketaan kierroksesta {alkuk+1}')
    Be=max(2,round(.05*C_.B)); Bq=round(C_.kasia*C_.B); Bn=C_.B-Bq-2*Be; TARK=dict(f32=jnp.float32,bf16=jnp.bfloat16); tark='f32'; tee=lambda t_:tee_askeleet(.2 if C_.koko=='iso' else 0.,Bn,Bq,Be,n,EI,VA,TARK[t_]); pala=None; PA=50 if not C_.koe else min(50,C_.koe); lrm=C_.lr or 6e-4; av=jax.random.PRNGKey(C_.siemen+1000*alkuk); aja=lambda T,q,lr:pala(T,q,lr,dev,*ME); pk=p_ny if not alkuk and C_.alku==C_.nyky else ennusta(T[3],dev,0,n)[0]; sv=ennusta_suunta(T[3],dev,0,n) if alkuk else None
    if askelia: tark=tark0; pala=tee(tark)
    for k in range(alkuk,C_.kierroksia):
        ME,tt=merkinnat(pk,sv); ls=[]; t1=time.time()
        if askelia==0:                                            # nopeus mitataan ensin, askelmäärä tuntien mukaan
            av,q=jax.random.split(av); AJAT={}; TAP={}; PS={}
            for t_ in TARK:
                pala=PS[t_]=tee(t_); aja(T,q,jnp.zeros(PA))[1].block_until_ready(); t2=time.time(); l_=aja(T,q,jnp.zeros(PA))[1].block_until_ready(); AJAT[t_]=(time.time()-t2)/PA; TAP[t_]=float(l_.mean())
            ok_=np.isfinite(TAP['bf16']) and abs(TAP['bf16']-TAP['f32'])<.02*abs(TAP['f32']); tark='bf16' if ok_ and AJAT['bf16']<.93*AJAT['f32'] else 'f32'; pala=PS[tark]; ms=AJAT[tark]; loki('tarkkuus: '+', '.join(f'{t_} {1e3*AJAT[t_]:.1f} ms (tappio {TAP[t_]:.4f})' for t_ in TARK)+f' -> käytetään {tark}'); askelia=C_.koe or max(PA*C_.kierroksia,int(C_.tunnit*3600/ms)); loki(f'{1e3*ms:.1f} ms / askel ({C_.B/ms:.0f} kuvaa/s) -> {askelia} askelta, kukin kuva keskimäärin {askelia*Bn/max(tt["kuvia"],1):.0f} kertaa'); t1=time.time()
        loppu=round(askelia*(k+1)/C_.kierroksia)
        while tehty<loppu:
            s=np.arange(tehty,tehty+PA); la=min(500,askelia*.05); lr=lrm*np.where(s<la,s/max(la,1),.02+.98*.5*(1+np.cos(np.pi*np.clip((s-la)/max(askelia-la,1),0,1)))); av,q=jax.random.split(av); T,l=aja(T,q,jnp.asarray(lr,jnp.float32)); tehty+=PA; ls.append(l)
        ls=np.concatenate([np.asarray(l) for l in ls]) if ls else np.array([np.nan]); loki(f'kierros {k+1}/{C_.kierroksia}: opetus {time.time()-t1:.0f} s, askel {tehty}, tappio {ls[:200].mean():.3f} -> {ls[-200:].mean():.3f}')
        p,z,h=ennusta(T[3],dev,0,n); pk=p; r=mittarit(f'kierros {k+1}',T[3],p,z,h); sv=suuntamitta(f'kierros {k+1}',T[3],r); ema={q:np.asarray(v) for q,v in T[3].items()}; vt=r['valinta']['lukupisteet']+.05*r.get('peitto',{}).get('lukupisteet',0.)+.2*r['suunta']['tappio'] if 'valinta' in r else -k
        if paras is None or vt<paras[0]: paras=(vt,k+1); np.savez(f'{C_.ulos}/{C_.nimi}_paras.npz',**ema,laki=np.array(L(x)),kierros=k+1); loki('  -> paras tähän asti (lukupisteet: valintapelit, keinotekoiset peitot ja kahvan suunta)')
        np.savez(f'{C_.ulos}/{C_.nimi}_viimeinen.npz',**ema,laki=np.array(L(x)),kierros=k+1); hist.append(dict(kierros=k+1,laki=L(x),tappio=float(ls[-200:].mean()),**r)); json.dump(dict(alku=r0,kierrokset=hist,askelia=askelia,koko=C_.koko,args=vars(C_)),open(f'{C_.ulos}/{C_.nimi}_tulos.json','w'),indent=1)
        pickle.dump(dict(T=jax.tree.map(np.asarray,T),k=k+1,hist=hist,paras=paras,askelia=askelia,tehty=tehty,tark=tark,paat=PAAT),open(tila+'.uusi','wb')); os.replace(tila+'.uusi',tila)
    loki(f'VALMIS {C_.nimi}: paras kierros {paras[1] if paras else "-"}')
if __name__=='__main__': main()
