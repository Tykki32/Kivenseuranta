"""Vaihemalli (käyttäjän ehdotus 31.12.): käsi kahvalla -> välivaihe -> vapaa; vaihtumishetkiä ei tiedetä vaan ne päätellään joka heitosta (piilomarkov, eteen-taakse).
Rata tulee kaukopään kierteestä, joten "aina sama kulma" ei sovi siihen. Tavoite kuvalle = r * huippu(radan kulma) + (1 - r) * tasajakauma, r = todennäköisyys, että kahva näkyy ja on radalla.
python3 opeta5.py lukija alku ulos askel B pelit   (lukija: verkko tai w1+y1 = kuvittain parempi osuma radalle)"""
import sys; sys.path[:0]=['/home/claude/tyo','/home/claude/tyo/app']
import numpy as np,os,pickle,gc,time,opeta as op,opeta4 as o4,harha2 as ha; from opeta4 import K,KUL,sarjat,mittaa,osa,rata,luot
U=1/60.
def huippu(th,s=4.5):
    e=(np.asarray(KUL)[None]-np.asarray(th)[:,None]+90)%180-90; q=np.exp(-.5*(e/s)**2); return q/q.sum(1,keepdims=True)
def osuma(p,th):
    """P(kuva | kahva radan kulmassa) suhteessa tasajakaumaan: verkon jakauman arvo radan kulmassa (levennettynä)."""
    return (p*huippu(th,5.)).sum(1)      # tasajakaumalla 1/60, täydellä osumalla noin 10/60
PIENI,RIIP=2.,.05
def vaiheet(t,L,ti):
    """L = osuma/U (n,). "En näe kahvaa" saa pienen palkkion (kerroin PIENI), radalla oleva varma kulma ison (L jopa 10), varma mutta radalta poikkeava lukema sakon (L << 1).
    Tilat: käsi (kahva ei näy), väli (näkyy puolet ajasta), vapaa. Peräkkäiset kuvat eivät ole riippumattomia: tilan päättelyssä RIIP sekuntia kuvia vastaa yhtä havaintoa. Palauttaa r."""
    n=len(t); L=np.clip(L,.02,30)/PIENI; v=np.array([.03,.5,.94]); E=(1-v)[None]+v[None]*L[:,None]; d=np.gradient(t) if n>1 else np.ones(1); E=E**np.clip(d/RIIP,.05,1)[:,None]; al=np.zeros((n,3)); be=np.ones((n,3)); al[0]=np.array([.75,.15,.1])*E[0]; al[0]/=al[0].sum(); T=[]
    for i in range(1,n):
        dt=max(t[i]-t[i-1],1e-3); a=1-np.exp(-dt/1.2); b=1-np.exp(-dt/.5); A=np.array([[1-a,a*.85,a*.15],[0,1-b,b],[0,0,1.]]); T.append(A); al[i]=(al[i-1]@A)*E[i]; al[i]/=al[i].sum()
    for i in range(n-2,-1,-1): be[i]=T[i]@(E[i+1]*be[i+1]); be[i]/=be[i].sum()
    g=al*be; g/=g.sum(1,keepdims=True); rk=v[None]*L[:,None]/((1-v)[None]+v[None]*L[:,None]); return (g*rk).sum(1),g
YLARAJA=720.       # opetuksessa enintään 2 kierrosta sekunnissa
def palkkio(th,r):
    """Palkkio kasvaa näkyvän kahvan kiertymän mukana neljänneskierrokseen asti: yksi vakiokulma ei selitä sarjaa, eikä liian suureksi luettu kierre hyödytä."""
    e=(np.diff(np.asarray(th,float))+90)%180-90; k=np.abs((e*np.minimum(r[1:],r[:-1])).sum()) if len(e) else 0; return float(np.clip(k/90,.1,1))
def merkitse(n,PP,w):
    f=f'M5_{n}_{w}.pkl'
    if os.path.exists(f): return pickle.load(open(f,'rb'))
    S=sarjat(n); D={}; t0=time.time(); Q=[]; G=[]; hyl=0; dm='T' if n.startswith('Turku') else 'H'
    for i,P in enumerate(PP):
        fe=f'E5_{n}_{w.split("_")[i]}.npy'
        if os.path.exists(fe) and len(np.load(fe,mmap_mode='r'))==sum(len(s['t']) for s in S): q=np.load(fe).astype(np.float32)
        else: q=np.concatenate([op.ennusta(P,np.concatenate([s['K'] for s in S[k:k+60]])) for k in range(0,len(S),60)]); np.save(fe,q.astype(np.float16))
        a=0
        for s in S: s['p' if i==0 else 'p1']=q[a:a+len(s['t'])]; a+=len(s['t'])
    for s in S: D.setdefault(s['h'],{})[s['paa']]=s
    for h,q in D.items():
        r=None
        if 'f' in q:
            b=q['f']
            if not b['kivi']: G.append((b['K'][::max(1,len(b['K'])//14)],None,None,dm+'x')); continue
            r=mittaa(b)
            if 'virhe' in r or not r['varma'] or (b['suunta'] and b['suunta']!=int(np.sign(r['omega_deg_s']))) or abs(r['omega_deg_s'])>YLARAJA: r=None; hyl+=1
            else:
                th=r['theta0_deg']+rata(b,r['omega_ml_deg_s'],r['t_keski']); L=osuma(b['p'],th)/U; L=np.clip(L,.02,30); G.append((b['K'],th%180,.94*L/(.06+.94*L),dm+'f'))
        if 'n' not in q or r is None: continue
        c=q['n']; g=c['t']>=c['ti']-.3
        if g.sum()<8: continue
        x=mittaa(osa(c,g))
        if 'virhe' in x: continue
        dt=r['t_keski']-x['t_keski']; v1,v2=x['vauhti'],r['vauhti']
        if dt<=0: continue
        mat=(3474.72-np.interp(x['t_keski'],c['t'],c['Y'])-np.interp(r['t_keski'],b['t'],b['Y']))/100
        if not .8<mat/dt/((v1+v2)/2)<1.25: hyl+=1; continue
        iv=np.log(v1/v2)/((v1-v2)/dt) if abs(v1-v2)>.05 else dt/v1; Q.append((c,g,float(np.sign(r['omega_deg_s'])*ha.ylos(r['omega_deg_s'],iv)),x['t_keski']))
    b=ha.radat([(c['t'][g],c['p'][g],c['Y'][g],om,ref) for c,g,om,ref in Q])[0] if len(Q)>=10 else np.zeros(12)
    B=ha.B; fb=lambda th:np.interp(th%180,np.r_[B[:-1]+7.5-180,B[:-1]+7.5,B[:-1]+7.5+180],np.r_[b,b,b]); nn=0; vh=[]; Rv=[]
    for c,g,om,ref in Q:
        a=KUL[c['p'].argmax(1)]; g=g&(luot(c['p'])>.5)
        if g.sum()<8: continue
        x=rata(c,om,ref); th=np.degrees(np.angle(np.exp(2j*np.radians(a-x))[g].mean())/2)+x
        for _ in range(4): e=(a-fb(th)-th+90)%180-90; th=th+np.median(e[g])
        e=(a-fb(th)-th+90)%180-90
        if not(np.median(abs(e[g]))<7 and (abs(e[g])<15).mean()>.6): continue
        L=np.maximum(osuma(c['p'],th+fb(th)),osuma(c['p1'],th) if 'p1' in c else 0)/U
        if abs(om)<25: z=c['t']>=c['ti']; G.append((c['K'][z],th[z]%180,np.full(z.sum(),.95),dm+'n')); continue      # hidas kierre ei erota kättä kahvasta: vain ohjelman irrotuksen jälkeen
        rv,ga=vaiheet(c['t'],L,c['ti']); z=c['t']>=c['t'][np.argmax(rv>.3)]-1.2 if (rv>.3).any() else np.zeros(len(rv),bool)
        if z.sum()<8: continue
        G.append((c['K'][z],th[z]%180,rv[z],dm+'n')); nn+=1; k=np.argmax(ga[:,2]>.5) if (ga[:,2]>.5).any() else -1; vh.append((c['t'][k]-c['ti'],(ga[:,1]).sum()*np.median(np.diff(c['t'])))); Rv.append(rv[z].mean())
    vh=np.array(vh) if vh else np.zeros((1,2)); print(f'{n}: sarjoja {len(S)}, lähi {nn}/{len(Q)}, hylätty {hyl}, vapaa {np.median(vh[:,0]):+.2f} s irrotusarviosta (10-90 % {np.percentile(vh[:,0],10):+.1f}..{np.percentile(vh[:,0],90):+.1f}), välivaihe {np.median(vh[:,1]):.2f} s, näkyvissä {np.mean(Rv) if Rv else 0:.0%}, harha '+' '.join('%+.0f'%x for x in b)+f' ({time.time()-t0:.0f} s)',flush=True)
    pickle.dump(G,open(f,'wb'),protocol=4); return G
_t=op.tavoite
def tavoite(a,s):
    """s = 3,5 + 100 * k: osuus k % tasajakaumaa (en näe kahvaa)."""
    s=np.asarray(s,float); k=np.clip(np.floor(s/100),0,100)/100; q=_t(a,np.where(k>=1,3.5,s-100*np.floor(s/100))); return ((1-k)[:,None]*q+k[:,None]/60).astype(np.float32)
if __name__=='__main__':
    luk,alku,ulos,askel,BB,nimet=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]),sys.argv[6].split(','); op.tavoite=tavoite
    assert abs(tavoite(np.array([10.]),np.array([10000.]))-1/60).max()<1e-6 and abs(tavoite(np.array([10.]),np.array([3.5]))-_t(np.array([10.]),np.array([3.5]))).max()<1e-6
    PP=[dict(np.load(x+'.npz')) for x in luk.split('+')]; f=open(ulos+'_K.bin','wb'); M=[]; ns=nt=0
    for n in nimet:
        for K_,a,r,dom in merkitse(n,PP,luk.replace('+','_')):
            np.ascontiguousarray(K_).tofile(f); m=len(K_)
            if a is None: a,s,pa=np.zeros(m),np.full(m,10000.),np.full(m,.5)
            else: s=3.5+100*np.round((1-np.clip(r,0,1))*99); pa=(.5+.5*np.clip(r,0,1))*palkkio(a,r)
            M.append((a,np.full(m,ns),np.array([dom]*m),pa,s)); ns+=1; nt+=m
        gc.collect()
    a_=np.concatenate([x[0] for x in M]); d_=np.concatenate([x[2] for x in M]); p_=np.concatenate([x[3] for x in M]); s_=np.concatenate([x[4] for x in M]); tas=np.ones(len(a_))      # kaikki kulmat yhtä usein (peilaus huomioiden)
    for d in set(d_):
        m=(d_==d)&(s_<9000)
        if m.sum()<500: continue
        l=lambda x:((x%180)//15).astype(int); H=np.bincount(l(a_[m]),p_[m],12)+np.bincount(l(-a_[m]+1e-6),p_[m],12); g=np.clip(H.mean()/H,.5,2.); tas[m]=g[l(a_[m])]; print('kulmajakauma',d,' '.join('%.1f'%(100*v/H.sum()) for v in H))
    i_=0
    for j_,x in enumerate(M): n_=len(x[0]); M[j_]=(x[0],x[1],x[2],x[3]*tas[i_:i_+n_],x[4]); i_+=n_
    f.close(); K_=np.memmap(ulos+'_K.bin',np.uint8,'r',shape=(nt,80,80,3)); a,se,do,pa,sg=(np.concatenate([x[i] for x in M]) for i in range(5)); print('ruutuja',{str(d):int((do==d).sum()) for d in set(do)},'sarjoja',ns,'heittopään näkyvyys %.2f'%np.mean(1-np.floor(sg[np.char.endswith(do.astype(str),'n')]/100)/100),flush=True)
    h=np.load('/home/claude/kivenseuranta/Netti_01_01/kierre_validointi/kulmaverkko_ihmisen_ruudut.npz'); ihm=(np.stack([np.pad(x,((12,12),(12,12),(0,0)),mode='edge') for x in h['tiles']]),h['kulma'])
    X=op.opeta(K_,a,sg,se,do,askelta=askel,lr=6e-4,B=BB,paino=pa,ihm=ihm,alku=dict(np.load(alku+'.npz')),ihm_osuus=.05,siemen=13); np.savez(ulos+'.npz',**X)
