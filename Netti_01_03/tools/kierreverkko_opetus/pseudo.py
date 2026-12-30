"""Pseudomerkinnät: verkon ruutujakaumat -> kiertorata molemmissa päissä, päät sidotaan hidastumislailla -> ruutukohtaiset kulmat opetukseen."""
import numpy as np,mittaa as m,rata2 as r2,opeta as op,pickle,os
C=.022
def tasoita(t,x):
    k=np.polynomial.polynomial.Polynomial.fit(t,x,min(4,len(t)-1)); w=np.ones(len(t))
    for _ in range(4):
        k=np.polynomial.polynomial.Polynomial.fit(t,x,min(4,max(1,len(t)//8)),w=w); r=x-k(t); s=1.5*np.median(abs(r))+.3; w=1/np.maximum(1,abs(r)/(2*s))
    return k(t)
RIVI=57.
RAJA=(7.,.65)
VENYMA={}     # peli -> pystyvenymä s: verkon näkemä kulma w(th)=atan2(s sin th, cos th)
def oikaise(p,s):
    if s==1.: return p
    th=np.radians(r2.KUL); w=np.degrees(np.arctan2(s*np.sin(th),np.cos(th)))%180; x=w/3.; i=np.floor(x).astype(int)%60; f=x-np.floor(x); l=np.log(np.clip(p,1e-7,None)); l=l[:,i]*(1-f)+l[:,(i+1)%60]*f; q=np.exp(l-l.max(1,keepdims=True)); return (q/q.sum(1,keepdims=True)).astype(np.float32)
def keskita(s,siirto=(0.,0.)):
    """112 px (Turku) -> 80 px: kiven rata tasoitettuna + vakiosiirto (px)."""
    K=s['kuvat']; 
    if K.shape[1]==80: return K,s['Y']
    import kansi
    k,o,Yk=kansi.keskita(s,rivi=RIVI)
    if k is not None: return k,Yk
    siirto=(0,15)
    import cv2; t=s['t']; Xs,Ys=tasoita(t,s['X']),tasoita(t,s['Y']); out=np.empty((len(K),80,80,3),np.uint8); c=(K.shape[1]-1)/2
    for i in range(len(K)):
        dx=-(Xs[i]-s['X'][i])*1.75+siirto[0]; dy=(Ys[i]-s['Y'][i])*1.75+siirto[1]   # sarake kasvaa -X:n suuntaan, rivi +Y
        out[i]=cv2.warpAffine(K[i],np.float32([[1,0,39.5-c-dx],[0,1,39.5-c-dy]]),(80,80),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return out,s['Y']
def ehdokkaat(p,t,ta,n=6,om_max=360.):
    P=r2.pen(p).astype(np.float32); T=max(t[-1]-t[0],.3); i=np.arange(len(t)) if len(t)<=90 else np.unique(np.linspace(0,len(t)-1,90).astype(int)); kk=len(t)/len(i)
    d=max(min(3.,8/T),.8); om=np.arange(-om_max,om_max+d,d); J=r2.pinta(P[i],ta[i],om)*kk+r2.ennakko(om,65.,.8)[:,None]; L=J.min(1)
    q=np.where((L<=np.r_[np.inf,L[:-1]])&(L<=np.r_[L[1:],np.inf]))[0]; q=q[np.argsort(L[q])][:n]; E=[]
    for a in q:
        o2=om[a]+np.linspace(-d,d,9); J2=r2.pinta(P,ta,o2)+r2.ennakko(o2,65.,.8)[:,None]; u,v=np.unravel_index(J2.argmin(),J2.shape); E.append((o2[u],r2.KUL[v],J2[u,v]))
    return sorted(E,key=lambda x:x[2])
def kasittele(P,nimet,siirto={},tul=True):
    S=[]
    for nimi in nimet:
        d=m.lataa(nimi)
        for h,n,f in m.jarjesta(d):
            q={}
            for nm,s in (('n',n),('f',f)):
                if s is None: continue
                o=m.ruudut(s,nm=='f'); 
                if o.sum()<8: continue
                K,Yk=keskita(s); K=K[o]; j=np.argsort(s['t'][o]); t=s['t'][o][j]; Y=Yk[o][j]; K=K[j]; p=oikaise(op.ennusta(P,K),VENYMA.get((nimi,nm),1.)); v=r2.nopeus(t,Y); lu=np.sort(p,1)[:,-7:].sum(1); w=lu>.5
                ref=np.average(t,weights=lu**2); ta=r2.tau(t,v,C,ref=ref); q[nm]=dict(K=K,t=t,p=p,ta=ta,lu=lu,w=w,ref=ref,v=float(np.interp(ref,t,v)),E=ehdokkaat(p,t,ta),Y=Y,nt=len(t))
            if not q: continue
            if len(q)==2:
                a,b=q['n'],q['f']; dt=b['ref']-a['ref']; iv=np.log(a['v']/b['v'])/((a['v']-b['v'])/dt) if abs(a['v']-b['v'])>.05 else dt/a['v']; R0=C*iv+.03; best=None
                for x in a['E']:
                    for y in b['E']:
                        e=6. if x[0]*y[0]<=0 else min(6.,.5*((np.log(abs(x[0])/abs(y[0]))-R0)/.18)**2); c=x[2]+y[2]+2*e
                        if best is None or c<best[0]: best=(c,x,y,e)
                a['v_']=best[1]; b['v_']=best[2]; sid=best[3]
            else:
                for x in q.values(): x['v_']=x['E'][0]
                sid=np.nan
            for nm,x in q.items():
                om,th,_=x['v_']; kul=(th+om*x['ta'])%180; res=(r2.KUL[x['p'].argmax(1)]-kul+90)%180-90; w=x['w']
                # tarkenna th0 mediaanilla
                g=w&(abs(res)<20); 
                if g.sum()>=5: kul=(kul+np.median(res[g]))%180; res=(r2.KUL[x['p'].argmax(1)]-kul+90)%180-90
                S.append(dict(om_itse=x['E'][0][0],peli=nimi,h=h['tunnus'],vari=h['vari'],paa=nm,K=x['K'],hog1=h['hog1_f']/d['fps'] if h['hog1_f'] else np.nan,kulma=kul,res=res,luot=x['lu'],omega=om,sid=sid,n=len(kul),nw=int(w.sum()),med=float(np.median(abs(res[w]))) if w.sum()>3 else 99.,inl=float((abs(res[w])<12).mean()) if w.sum()>3 else 0.,T=float(x['t'][-1]-x['t'][0]),t=x['t'],Y=x['Y'],ref=x['ref'],v=x['v'],p=x['p']))
    return S
def on_kivi(s):
    """Punainen kivi: kannen väri näkyy ainakin osassa ruutuja (peli 05: seuranta oli ihmisen päässä)."""
    import vari
    if s['vari']!='punainen' or 'K' not in s or len(s['K'])==0 or s['peli'].startswith('Turku_N6') or s['peli'].startswith('Turku_bLgm'): return True
    return float(np.percentile(vari.osuus(s['K'],'punainen'),90))>=.13
def hyva(s,med=None,inl=None):
    med,inl=(med or RAJA[0]),(inl or RAJA[1]); return s['nw']>=8 and on_kivi(s) and s['med']<med and s['inl']>=inl and (s['T']>=.6) and not(s['sid']>=5.9 and s['inl']<.85)
def aineisto(S,**k):
    G=[s for s in S if hyva(s,**k)]; K=np.concatenate([s['K'] for s in G]); a=np.concatenate([s['kulma'] for s in G]); se=np.concatenate([[i]*s['n'] for i,s in enumerate(G)]); do=np.concatenate([[('T' if s['peli'].startswith('Turku') else 'H')+s['paa']]*s['n'] for s in G])
    r=np.concatenate([s['res'] for s in G]); lu=np.concatenate([s['luot'] for s in G]); pa=np.where((abs(r)>25)&(lu>.6),.15,1.); sg=np.full(len(a),3.5); return dict(K=K,a=a,s=sg,sarja=se,dom=do,paino=pa,G=G)
if __name__=='__main__':
    import sys,kulmaverkko as kv,collections
    S=kasittele(kv.lataa('kulmaverkko_paino_pieni.npz')['P'],sys.argv[1:]); 
    for nm in 'nf': g=[s for s in S if s['paa']==nm]; print(nm,'sarjoja',len(g),'hyvia',sum(hyva(s) for s in g),'med',np.round(np.percentile([s['med'] for s in g],[25,50,75,90]),1),'inl',np.round(np.percentile([s['inl'] for s in g],[10,25,50,75]),2))
    print([ (s['h'],round(s['omega']),round(s['med'],1),round(s['inl'],2),s['nw'],round(s['sid'],1)) for s in S if s['paa']=='f' and not hyva(s)])
