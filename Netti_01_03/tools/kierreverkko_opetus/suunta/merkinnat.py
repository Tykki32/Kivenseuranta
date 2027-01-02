"""Opetusmerkinnät yksittäisille kuville. Samat säännöt kuin aiemmin:
  * verkko näkee aina vain yhden kuvan; nopeuksia ja aikoja käyttää vain hidastumismalli (laki.py)
  * PÄÄSÄÄNTÖ: kulmasta palkitaan ja rangaistaan vain siellä, missä oikea kulma tiedetään (varma_alue), ja silloin aina samalla tavalla: varma oikea = paras, "en näe" = keskellä, varma väärä = huonoin.
    Tavoite on silloin aina tarkka oikea kulma, näkivätpä vanhat verkot kahvan tai eivät: verkko oppii itse, kuinka varma voi olla. Missä oikeaa kulmaa ei tiedetä, kuva jää pois tai saa pienen painon.
  * käyrä paikallisesti pielessä (kayra_vinossa) -> kuva pois, jottei oikeasta lukemasta rangaista
  * käsi kahvalla: kierteen alku haetaan aina kulmista (paikallaan -> tasainen kierre, taite), koko sarjan pituudelta, ei koskaan verkon omasta käsiarviosta. Rata sovitetaan vain sen jälkeisiin kuviin.
    Käden tavoite on todennäköisyys, joka laskee 1 -> 0 kierteen alun kohdalla (KASI_TAU); tavoite vain heitoista, joissa taite on selvä, ja vain heittopäästä
  * käsivaiheen kulma opetetaan pienellä painolla. Varmuus etenee irrotushetkestä taaksepäin kuva kerrallaan (ketju): palkkio tulee irrotuksen puoleisten naapurien varmuudesta ja yhteisestä kulmasta.
    Tavoite on todennäköisyys: ketjun varmuus C oikealle kulmalle, loput "en näe". Jos ketju on katkennut mutta kaksi verkkoa on varmoja ja samaa mieltä, kuva jää pois (lukema voi olla oikea).
  * palkkio kasvaa kiertymän mukana neljänneskierrokseen asti, enintään 2 kierrosta sekunnissa, kaikki kulmat yhtä usein (ei jämähdä yhteen kulmaan)
Heittopään rata = kaukopään kierre siirrettynä taaksepäin hidastumismallilla; kulmat luetaan kuvista."""
import numpy as np,laki
KUL=np.arange(60)*3.; U=1/60.; YLARAJA=720.; KASI_TAU=.08; KASI_PAINO=.4; KASI_LEVEA=.15; KETJU_S=3.; LEVEA=15.; BB=np.arange(0,181,15.)
def huippu(th,s): e=(KUL[None]-np.asarray(th)[:,None]+90)%180-90; q=np.exp(-.5*(e/s)**2); return q/q.sum(1,keepdims=True)
def osuma(p,th): return (p*huippu(th,5.)).sum(1)
def lukemat(p):
    """jakaumat (n, 60) -> kulma (huipun painopiste) ja huipun osuus"""
    j=p.argmax(1); ix=(j[:,None]+np.arange(-3,4))%60; w=np.take_along_axis(p,ix,1).astype(np.float32); m=w.sum(1); return ((KUL[j]+3*(w*np.arange(-3,4)).sum(1)/np.maximum(m,1e-6))%180).astype(np.float64),m
def palkkio(th,r):
    e=(np.diff(np.asarray(th,float))+90)%180-90; k=np.abs((e*np.minimum(r[1:],r[:-1])).sum()) if len(e) else 0; return float(np.clip(k/90,.1,1))
def rob(M,d,it=8):
    w=np.ones(len(d))
    for _ in range(it): W=M*w[:,None]; x=np.linalg.solve(W.T@W+1e-6*np.eye(M.shape[1]),W.T@(d*w)); r=d-M@x; w=1/np.sqrt(1+(r/3.)**2)
    return x,float(np.log1p((r/3.)**2).sum())
def taite(t,d,sg,jaa=.7):
    """d = luettu kulma - rata. Hetki, josta alkaen kuvat noudattavat rataa (sitä ennen kierre on hitaampi: käsi kahvalla) -> (hetki tai None, hyöty)"""
    if len(t)<16: return None,0.
    d=d.copy()
    for i in range(len(d)-2,-1,-1): r=np.median(d[i+1:i+6]); d[i]=r+(d[i]-r+90)%180-90
    t0=t[-1]; e=np.r_[np.ones(len(t)),0.]; b=np.r_[t-t0,3/8.]; y=np.r_[d,0.]; c0=rob(np.c_[e,b],y)[1]; B=None      # viimeinen rivi: radan kierre saa poiketa kaukopään ennusteesta noin 8 °/s
    for tc in np.arange(t[0]+.2,t[-1]-jaa,.05):
        if (t<tc).sum()<5 or (t>=tc).sum()<8: continue
        x,c=rob(np.c_[e,b,np.r_[np.minimum(t-tc,0),0.]],y)
        if B is None or c<B[0]: B=(c,tc,x[2])
    if B is None: return None,0.
    h=(c0-B[0])*min(1,60/len(t)); return (float(B[1]) if h>15 and -B[2]*sg>25 else None),h
def kayran_alku(t,e,c,sg,ti):
    """e = lukema - rata, c = huipun osuus. Alku on viimeinen hetki, jota ennen varmat lukemat eivät ole radalla (> 9°) ja jonka jälkeen ne ovat (-> hetki tai None). Haku vain heiton alusta: enintään 1,2 s irrotusarvion jälkeen."""
    k=np.nonzero(c>.6)[0]
    if len(k)<12: return None
    x=e[k]*sg; u=t[k]; b=None
    for j in range(3,len(k)-8):
        if u[j]>ti+1.2: break
        a=x[max(0,j-4):j]; l=x[j:j+6]
        if u[j]-u[j-1]<.4 and np.median(abs(a))>9 and abs(a[-1])>5 and np.median(abs(l))<6 and (abs(x[:j])<8).mean()<.35: b=float(.5*(u[j-1]+u[j]))
    return b
def ketju(t,a,c,tc,th,ikkuna=.2,ajautuma=45.,tuki=None,haipuu=KETJU_S):
    """Varmuus etenee irrotushetkestä tc taaksepäin: kuvan palkkio tulee irrotuksen puoleisista naapureista (kuinka varmoja ne ovat ja osuvatko ne ketjun kulmaan), ei kuvan omasta varmuudesta.
    Rajat: lukeman on saatava tukea verkolta, jota ei ole opetettu näillä merkinnöillä (tuki 0...1), ja varmuus haipuu ajan mukana (haipuu, s) -> verkko ei pääse vahvistamaan omia arvauksiaan käsivarresta.
    a, c = lukemat ja niiden huipun osuus. -> kuvittain ketjun kulma ja palkkio 0...1 (irrotuksen jälkeen radan kulma ja 1)"""
    n=len(t); K=np.array(th,float)%180; C=np.ones(n); q=np.zeros(n); m0=m=float(np.interp(tc,t,th)); var=np.clip((c-.35)/.3,0,1)*(1. if tuki is None else tuki)
    for i in np.nonzero(t>=tc)[0]: q[i]=var[i]*np.clip((14-abs((a[i]-th[i]+90)%180-90))/9,0,1)
    for i in np.nonzero(t<tc)[0][::-1]:
        w=np.nonzero((t>t[i])&(t<=t[i]+ikkuna))[0]
        if len(w)==0: C[i]=0; K[i]=m%180; continue
        C[i]=min(1.,1.15*q[w].mean())*np.exp(-(t[w[0]]-t[i])/haipuu); u=q[w]
        if u.sum()>.3: x=np.array([(a[j]-m+90)%180-90 for j in w]); m+=.5*float((u*x).sum()/u.sum())      # ketjun kulma seuraa varmoja naapureita
        if abs(m-m0)>ajautuma: C[i]=0
        K[i]=m%180; q[i]=C[i]*var[i]*np.clip((14-abs((a[i]-m+90)%180-90))/9,0,1)
    return K,C
def varma_alue(t,e,c,tauko):
    """Kuvat, joiden kohdalla oikea kulma tiedetään käyrältä. e = lukema - käyrä, c = huipun osuus.
    Luotettava osuma: kuudesta peräkkäisestä varmasta lukemasta vähintään viisi on alle 8° päässä käyrästä. Alue on pisin jakso, jossa osumien väliin jää enintään tauko s: siinä välissä kiven on täytynyt pyöriä käyrää pitkin, vaikka kahva olisi peitossa."""
    k=np.nonzero(c>.5)[0]; z=np.zeros(len(t),bool)
    if len(k)<6: return z
    o=abs(e[k])<8; h=np.zeros(len(k),bool)
    for j in np.nonzero(np.convolve(o.astype(float),np.ones(6),'valid')>4.5)[0]: h[j:j+6]=True
    q=k[h&o]
    if len(q)<5: return z
    g=np.r_[0,np.nonzero(np.diff(t[q])>tauko)[0]+1,len(q)]; i=int(np.argmax(np.diff(g))); z[q[g[i]]:q[g[i+1]-1]+1]=True; return z
def kayra_vinossa(t,e,c):
    """Kuvat, joissa käyrä on paikallisesti pielessä: lähikuvien (0,25 s) varmat lukemat poikkeavat käyrästä 7-25° yhdessä ja pyörivät kiven mukana (poikkeama pysyy samana).
    Jalka, harja ja käsivarsi eivät pyöri kiven mukana, joten niistä luettu poikkeama muuttuu koko ajan, ja niistä rangaistaan."""
    o=np.zeros(len(t),bool); s=c>.5
    for i in range(len(t)):
        k=s&(abs(t-t[i])<=.25)
        if k.sum()>=5: m=np.median(e[k]); o[i]=7<abs(m)<25 and np.median(abs(e[k]-m))<3
    return o
def kasikulmat(t,a,ok,tc,th):
    """kulma kuvissa ennen irtoamista: lähikuvien (0,25 s) yhteinen lukema; kelpaa, kun lukemat ovat samaa mieltä ja jatkuvat radan alkuun"""
    o=np.zeros(len(t)); hy=np.zeros(len(t),bool)
    for i in np.nonzero(t<tc)[0]:
        k=ok&(t<tc+.05)&(abs(t-t[i])<=.25)
        if k.sum()<5: continue
        m=np.degrees(np.angle(np.exp(2j*np.radians(a[k])).mean())/2); dt=t[k]-t[i]; w=np.ones(k.sum()); b0=b1=0.
        for _ in range(4):                                                                     # paikallinen suora: käsikin voi kääntää kahvaa tasaisesti
            r=(a[k]-m+90)%180-90; M=np.c_[np.ones(len(dt)),dt]*w[:,None]; b0,b1=np.linalg.solve(M.T@M+np.diag([1e-6,3e-3]),M.T@(r*w)); w=1/np.sqrt(1+((r-b0-b1*dt)/3)**2)
        o[i]=(m+b0)%180; hy[i]=np.median(abs(r-b0-b1*dt))<4.5
    l=hy&(t>tc-.35); jatkuu=l.sum()>=3 and np.median(abs((o[l]-np.interp(tc,t,th)+90)%180-90))<25
    return o,hy&jatkuu
class Aineisto:
    """meta: sarjat; t, Y, v kuvittain. Sarjan i kuvat ovat a[i]:a[i+1]."""
    def __init__(s,meta,t,Y,v):
        s.meta=meta; s.t=t; s.Y=Y.astype(float); s.v=np.clip(v.astype(float),.08,6.); s.v0=v; s.a=np.r_[0,np.cumsum([m['n'] for m in meta])].astype(int); s.heitot={}; s.irti={}      # irti: heittopään sarja -> hetki, jolloin käsi irtosi
        for i,m in enumerate(meta): s.heitot.setdefault((m['peli'],m['h']),{})[m['paa']]=i
    def vali(s,i): return slice(s.a[i],s.a[i+1])
    def parit(s,pelit=None):
        """heitot, joissa molemmat päät varmoja ja kiven rata tunnetaan: indeksit ja laki.kaikki:n taulukko (alkuarvot)"""
        O=[]
        for (p,h),q in s.heitot.items():
            if (pelit is not None and p not in pelit) or 'n' not in q or 'f' not in q: continue
            n,f=s.meta[q['n']],s.meta[q['f']]
            if not(n['varma'] and f['varma'] and n['rata'] and n['om']*f['om']>0 and f['ref']>n['ref']): continue
            O.append((q['n'],q['f']))
        return O
    def taulukot(s,O,al,mm,etu=.6):
        """kuvien valinta kierteen sovitukseen: huippu > 0,5, vauhti > 0,1 m/s, heittopäässä 0,6 s ennen irrotusarviota alkaen"""
        I=[];t=[];v=[];a=[];w=[];H=[];k=0;pid=[]
        for u,(i,j) in enumerate(O):
            X=[]
            for q in(i,j):
                z=s.vali(q); m=s.meta[q]; g=(mm[z]>.5)&(s.v0[z]>.1)
                if m['paa']=='n': g&=s.t[z]>=(max(s.irti[q]+.05,m['ti']-etu if etu<=0 else -1e9) if q in s.irti else m['ti']-etu)
                X.append((s.t[z][g],s.v[z][g],al[z][g],np.full(g.sum(),min(1.,90/max(g.sum(),1)))))
            if len(X[0][0])<8 or len(X[1][0])<8: continue
            n0,n1=len(X[0][0]),len(X[1][0]); I.append((k,k+n0,k+n0+n1)); k+=n0+n1; r=[int(np.argmin(abs(X[e][0]-s.meta[q]['ref']))) for e,q in enumerate((i,j))]
            for e in(0,1): t.append(X[e][0]);v.append(X[e][1]);a.append(X[e][2]);w.append(X[e][3])
            H.append((r[0],abs(s.meta[i]['om']),np.sign(s.meta[j]['om']),r[1],abs(s.meta[j]['om']),X[0][1][r[0]],X[1][1][r[1]],X[1][0][r[1]]-X[0][0][r[0]])); pid.append(u)
        if not I: return np.zeros((0,3),np.int64),*(np.zeros(0) for _ in range(4)),np.zeros((0,8)),pid
        return np.array(I,np.int64),np.concatenate(t),np.concatenate(v),np.concatenate(a),np.concatenate(w),np.array(H,float),pid
def harha(X):
    """verkon kulmaharha b(kulma) heittopäässä: luettu - radan kulma, 15 asteen lokeroina, pelin kaikista heitoista"""
    b=np.zeros(12)
    for it in range(12):
        R=[];T=[]
        for x,a in X:
            th=np.degrees(np.angle(np.exp(2j*np.radians(a-x)).mean())/2)+x
            for _ in range(3): r=(a-fb(b,th)-th+90)%180-90; th=th+np.median(r)
            r=(a-th+90)%180-90; ok=abs(r)<30; R.append(r[ok]); T.append(th[ok]%180)
        R,T=np.concatenate(R),np.concatenate(T); i=np.digitize(T,BB)-1; b=np.array([np.median(R[i==k]) if (i==k).sum()>15 else 0 for k in range(12)]); b-=b.mean()
    return b
def fb(b,th): return np.interp(th%180,np.r_[BB[:-1]+7.5-180,BB[:-1]+7.5,BB[:-1]+7.5+180],np.r_[b,b,b])
def katko(t,v,al,om,sg,L):
    """Kaukopään sarja: ensimmäisen äkillisen kierteen muutoksen (törmäys) hetki tai None. Rata sovitetaan alusta hetkeen T; katko, jos seuraavat 0,7 s poikkeavat siitä yhtenäisesti."""
    if len(t)<20: return None
    for T in np.arange(1.2,t[-1]-t[0]-.3,.2):
        a=t-t[0]<=T; b=(t-t[0]>T)&(t-t[0]<=T+.7)
        if a.sum()<12 or b.sum()<5: continue
        i=int(a.sum()//2); z=laki.pyora(t[a],v[a],al[a],np.ones(a.sum()),i,om,sg,*L)
        if z[4]>5: continue
        o=np.empty(len(t)); laki.rata(t,v,i,z[1],*L,o); e=(al-z[2]-sg*o+90)%180-90; x=e[b]; w=np.sqrt(z[3])*(T/2+.35)
        if np.median(abs(x))>12+2*w and abs(np.median(x))>10+2*w and np.median(abs(e[a]))<5: return float(t[0]+T)
    return None
def merkitse(D,pelit,p,pv,L,p3=None,pk=None):
    """D aineisto, p lukijan jakaumat, pv ja p3 muut lukijat (vain näkyvyyteen käyrällä), pk = käsivaiheen ketjun lukija (opetettava verkko itse), L = (C, p, q).
    Palauttaa kuvittain kulma, varmuus r, otantapaino, tilasto, käden tavoite (todennäköisyys 0...1, -1 = ei tiedossa), tavoitteen leveys,
    oikea kulma tiedossa (vapaa kivi luotettavalla käyrällä) ja vanhojen verkkojen näyttö käyrän kulmasta (vain tilastoihin ja kokeiden kuvien valintaan)."""
    N=len(D.t); A=np.zeros(N,np.float32); Rk=np.zeros(N,np.float32); W=np.zeros(N,np.float32); S=np.full(N,-1,np.int32); dom=np.full(N,-1,np.int8); Ka=np.full(N,-1,np.float32); Sg=np.full(N,3.5,np.float32); Ti=np.zeros(N,bool); Nk=np.zeros(N,np.float32); ak,mk=lukemat(p if pk is None else pk); av,mv=lukemat(pv); tuki=lambda z:np.clip((mv[z]-.25)/.25,0,1)*np.clip((20-abs((av[z]-ak[z]+90)%180-90))/10,0,1); nahty=lambda z,th:np.maximum(np.maximum(osuma(p[z],th),osuma(pv[z],th)),osuma(p3[z],th) if p3 is not None else 0.); al,mm=lukemat(p); sama=(mm>.6)&(mv>.5)&(abs((al-av+90)%180-90)<6); T=dict(kauko=0,lahi=0,hyl=0,eikivi=0,katkoja=0,pois=0,taitteita=0,alkuja=0,yksin=0,ristiriita=0,vinossa=0,peitossa=0,kasikulmia=0.); irr=[]; peli={}
    for (g,h),q in D.heitot.items():
        if g in pelit: peli.setdefault(g,[]).append(q)
    yks=[]; D.kayra={}
    for g,Hs in peli.items():
        dt_='T' if g.startswith('Turku') else 'H'; Q=[]
        for q in Hs:
            if 'f' not in q: continue
            j=q['f']; z=D.vali(j); m=D.meta[j]
            if not m['kivi']:
                ix=np.arange(z.start,z.stop)[::max(1,m['n']//14)]; W[ix]=.5; S[ix]=j; dom[ix]=2+3*(dt_=='T'); T['eikivi']+=1; continue
            if m['om'] is None or (m['suunta'] and m['suunta']!=int(np.sign(m['om']))) or abs(m['om'])>YLARAJA: T['hyl']+=1; continue
            t,v=D.t[z],D.v[z]; ok=(mm[z]>.5)&(D.v0[z]>.1)
            if ok.sum()<8: T['hyl']+=1; continue
            tk=katko(t[ok],v[ok],al[z][ok],abs(m['om']),float(np.sign(m['om'])),L); ennen=np.ones(len(t),bool)
            if tk is not None: ennen=t<=tk-.1; ok&=ennen; T['katkoja']+=1; T['pois']+=int((~ennen).sum())      # törmäyksen jälkeiset kuvat eivät noudata rataa: pois opetuksesta
            if ok.sum()<8: T['hyl']+=1; continue
            r=laki.pyora(t[ok],v[ok],al[z][ok],np.full(ok.sum(),min(1.,90/ok.sum())),int(np.argmin(abs(t[ok]-m['ref']))),abs(m['om']),float(np.sign(m['om'])),*L)
            if not((m['varma'] and r[4]<7 and r[5]>=.65) or (ok.sum()>=15 and r[4]<4 and r[5]>.8 and np.sqrt(r[3])<.15*max(r[1],1))) or r[1]>=YLARAJA-1: T['hyl']+=1; continue
            i0=int(np.argmin(abs(t-t[ok][int(np.argmin(abs(t[ok]-m['ref'])))]))); o=np.empty(len(t)); laki.rata(t,v,i0,r[1],*L,o); sg=np.sign(m['om']); th=r[2]+sg*o; Lk=np.clip(nahty(z,th)/U,.02,30); rk=.94*Lk/(.06+.94*Lk); e_=(al[z]-th+90)%180-90; c_=np.where(ok,mm[z],0.); kay=(D.v0[z]>.1)&ennen
            zo=varma_alue(t,e_,c_,1.)&kay; vino=kayra_vinossa(t,e_,c_); rv=np.where(zo,np.maximum(rk,.94),rk); w=(.5+.5*rv)*np.where(zo,1.,np.where(rk>.5,.5,0.)); ris=sama[z]&~zo&(abs(e_)>8)      # alueen ulkopuolella oikeaa kulmaa ei tiedetä: kahden verkon yhteisestä eri mielestä ei rangaista
            ix=np.arange(z.start,z.stop); A[ix]=th%180; Rk[ix]=rv; W[ix]=np.where(vino|ris,0.,w)*palkkio(th[zo],rv[zo])*kay; S[ix]=np.where(kay,j,-1); dom[ix]=0+3*(dt_=='T'); Ti[ix]=zo&~vino; Nk[ix]=rk; T['kauko']+=1; T['vinossa']+=int((vino&zo).sum()); T['ristiriita']+=int((ris&kay).sum()); T['peitossa']+=int((zo&~vino&(rk<=.5)).sum())
            D.kayra[j]=dict(th=th.copy(),om=float(sg*r[1]),var=float(r[3])+1.,zo=zo&~vino)
            if 'n' not in q: continue
            i=q['n']; n=D.meta[i]; y=D.vali(i)
            if n['om'] is None or n['ref'] is None: continue
            tn,vn=D.t[y],D.v[y]; gg=tn>=n['ti']-.3; dT=t[i0]-n['ref']
            if gg.sum()<8 or dT<=0: continue
            v1,v2=float(np.interp(n['ref'],tn,vn)),float(v[i0]); mat=(3474.72-np.interp(n['ref'],tn,D.Y[y])-D.Y[z][i0])/100
            if not .8<mat/dT/((v1+v2)/2)<1.25: T['hyl']+=1; continue
            Q.append((i,j,gg,sg*laki.takaisin(r[1],v1,v2,dT,*L),n['ref']))
        kay_=set(x[0] for x in Q)
        for q in Hs:                                                                        # heitot, joiden kaukopäätä ei saatu: heittopään oma tasainen kierre riittää (tiukemmat ehdot, pienempi paino)
            if 'n' not in q or q['n'] in kay_: continue
            i=q['n']; n=D.meta[i]
            if not n['varma'] or not n['kivi'] or n['om'] is None or n['ref'] is None or not 25<=abs(n['om'])<YLARAJA or (n['suunta'] and n['suunta']!=int(np.sign(n['om']))): continue
            gg=D.t[D.vali(i)]>=n['ti']-.3
            if gg.sum()>=15: Q.append((i,None,gg,float(n['om']),n['ref']))
        X=[]; B=np.zeros(12); R=[]
        for i,j,gg,om,ref in Q:
            y=D.vali(i); tn=D.t[y]; o=np.empty(len(tn)); laki.rata(tn,D.v[y],int(np.argmin(abs(tn-ref))),abs(om),*L,o); x=np.sign(om)*o; hyva=mm[y]>.5; ok=gg&hyva; tc=None; hyo=99.; ti=D.meta[i]['ti']
            k=hyva; myo=k&(tn>=min(ti+.4,tn[-1]-.8))
            if abs(om)>=25 and myo.sum()>=8:
                m=np.degrees(np.angle(np.exp(2j*np.radians(al[y]-x))[myo].mean())/2); tc,hyo=taite(tn[k],(al[y][k]-x[k]-m+90)%180-90,float(np.sign(om)))
                if tc is not None: T['taitteita']+=1
            if tc is not None: ok=hyva&(tn>=tc+.05)
            D.irti.pop(i,None); R.append((x,ok,tc,hyo))
            if ok.sum()>=10: X.append((x[ok],al[y][ok]))
        if len(X)>=10: B=harha(X)
        for (i,j,gg,om,ref),(x,ok,tc,hyo) in zip(Q,R):
            if ok.sum()<8 or abs(om)>YLARAJA: continue
            selva=tc is not None
            y=D.vali(i); tn=D.t[y]; a=al[y]; th=np.degrees(np.angle(np.exp(2j*np.radians(a-x))[ok].mean())/2)+x
            for _ in range(4): e=(a-fb(B,th)-th+90)%180-90; th=th+np.median(e[ok])
            tark=False; oma=None; k=np.nonzero(ok)[0]                                                     # heiton oma kierre: kaukopäästä mallilla siirretty arvo on vain ennakkotieto (harjaus ym. hajonta), heittopään omat lukemat tarkentavat
            if len(k)>=15 and abs(om)>=8 and tn[k[-1]]-tn[k[0]]>.6:
                q=laki.pyora(tn[k].astype(float),D.v[y][k],((a-fb(B,th))[k])%180,np.full(len(k),min(1.,45/len(k))),len(k)//2,abs(om),float(np.sign(om)),*L); sm=3.3**2+(.15*abs(abs(om)-abs(D.meta[j]['om'] or om)))**2 if j is not None else 30.**2; sn=q[3]+1.
                if q[4]<6 and q[5]>.7: oma=(float(q[1]),float(sn))
                tark=q[4]<4 and q[5]>.8
                if q[4]<6:
                    w=sm/(sm+sn); o1=abs(om); uo=float(np.clip(w*q[1]+(1-w)*o1,1,YLARAJA)); o=np.empty(len(tn)); laki.rata(tn,D.v[y],int(np.argmin(abs(tn-ref))),uo,*L,o); x=np.sign(om)*o; T.setdefault('tarkennus',[]).append(uo-o1); om=np.sign(om)*uo
                    th=np.degrees(np.angle(np.exp(2j*np.radians(a-x))[ok].mean())/2)+x
                    for _ in range(4): e=(a-fb(B,th)-th+90)%180-90; th=th+np.median(e[ok])
            e=(a-fb(B,th)-th+90)%180-90
            if tc is None and abs(om)>=25:                                                      # ei selvää taitetta: käyrän alku sieltä, mistä varmat lukemat alkavat noudattaa rataa; vakio uudelleen vain sen jälkeisistä kuvista
                tc=kayran_alku(tn,e,mm[y],float(np.sign(om)),D.meta[i]['ti'])
                if tc is not None:
                    o2=(mm[y]>.5)&(tn>=tc+.02)
                    if o2.sum()<8: tc=None
                    else:
                        ok=o2; T['alkuja']=T.get('alkuja',0)+1
                        for _ in range(4): e=(a-fb(B,th)-th+90)%180-90; th=th+np.median(e[ok])
                        e=(a-fb(B,th)-th+90)%180-90
            if j is None:
                if not tark: continue
                T['yksin']=T.get('yksin',0)+1; yks.append(i)
            if not(np.median(abs(e[ok]))<7 and (abs(e[ok])<15).mean()>.6): continue
            ix=np.arange(y.start,y.stop); ti=D.meta[i]['ti']; zo=varma_alue(tn,e,mm[y],.35)          # lyhyt tauko: paikallaan pidetyn kiven kulma osuu taaksepäin jatkettuun käyrään myös sattumalta
            if tc is not None: zo&=tn>=tc
            if abs(om)<25: zo&=tn>=ti-.3                                                       # hidas kierre ei erota kättä kahvasta
            if zo.sum()<8: T['hyl']+=1; continue
            if selva: D.irti[i]=tc; irr.append(tc-ti)
            D.kayra[i]=dict(th=th.copy(),om=float(om),var=oma[1] if oma else 25.,oma=oma,zo=zo&~kayra_vinossa(tn,e,mm[y]),selva=selva,ta=float(tc) if tc is not None else float(tn[zo][0]))
            ta=float(tc) if tc is not None else float(tn[zo][0]); kasi=tn<ta; z=tn>=ta-1.3        # ta = käyrän alku: selvä taite, tarkennettu alku tai ensimmäinen luotettava osuma
            ah,hy=kasikulmat(tn,a,mm[y]>.5,ta,th); kk,C=ketju(tn,ak[y],mk[y],ta,th,tuki=tuki(y)); ah=np.where(hy&(abs((ah-kk+90)%180-90)<8),ah,kk)      # varmuus C naapureista; kulma lähikuvien yhteinen, jos se on ketjun kanssa samaa mieltä
            Lk=np.clip(nahty(y,th+fb(B,th))/U,.02,30); rk=.94*Lk/(.06+.94*Lk); vino=kayra_vinossa(tn,e,mm[y])&~kasi
            rv=np.where(kasi,.94*C,np.where(zo,np.maximum(rk,.94),rk)); tav=np.where(kasi,ah,th); w=np.where(kasi,KASI_LEVEA+(KASI_PAINO-KASI_LEVEA)*C,(.5+.5*rv)*np.where(zo,1.,np.where(rk>.5,.5,0.)))
            ris=sama[y]&np.where(kasi,(C<.5)|(abs((a-ah+90)%180-90)>8),~zo&(abs(e)>8))              # oikeaa kulmaa ei tiedetä, mutta kaksi verkkoa on varmoja ja samaa mieltä: lukema voi olla oikea, joten siitä ei rangaista
            A[ix[z]]=tav[z]%180; Rk[ix[z]]=rv[z]; W[ix[z]]=(np.where(vino|ris,0.,w)*palkkio(th[zo],rv[zo]))[z]; S[ix[z]]=i; dom[ix[z]]=1+3*(dt_=='T')
            Sg[ix[z]]=np.where(kasi,4.,np.hypot(3.5,min(abs(om),100.)*.07*np.exp(-np.maximum(tn-ta,0)/.1)))[z]      # käyrän alun hetki tiedetään noin 0,1 s tarkkuudella: aivan alussa tavoite on hieman leveämpi
            Ti[ix]=zo&~kasi&~vino; Nk[ix]=rk; T['lahi']+=1; T['kasikulmia']+=float(C[z&kasi].sum()); T['kasia_']=T.get('kasia_',0)+int((z&kasi).sum()); T['vinossa']+=int((vino&zo).sum()); T['ristiriita']+=int((ris&z).sum()); T['peitossa']+=int((zo&~vino&(rk<=.5)).sum())
            if selva: Ka[ix[z]]=(1/(1+np.exp(np.clip((tn-tc)/KASI_TAU,-30,30))))[z]              # käden tavoite vain selvistä kierteen aluista
    for i in yks: W[D.vali(i)]*=.7
    # kaikki kulmat yhtä usein (peilaus huomioiden)
    for d in range(6):
        k=(dom==d)&(S>=0)&(W>0)
        if d%3==2 or k.sum()<500: continue
        l=lambda x:((x%180)//15).astype(int); h=np.bincount(l(A[k]),W[k],12)+np.bincount(l(-A[k]+1e-4),W[k],12); W[k]*=np.clip(h.mean()/h,.5,2.)[l(A[k])]
    # otanta: alueen massa ~ sqrt(sarjojen määrä), sarjan massa ~ sqrt(kuvien määrä)
    kay=(S>=0)&(W>0); pr=np.zeros(N); 
    for d in range(6):
        k=kay&(dom==d)
        if not k.any(): continue
        _,inv,cs=np.unique(S[k],return_inverse=True,return_counts=True); x=1/np.sqrt(cs[inv]); pr[k]=x*np.sqrt(len(cs))/x.sum()
    pr*=W; pr/=pr.sum()
    T['tarkennus']=float(np.median(np.abs(T['tarkennus']))) if T.get('tarkennus') else 0.; T.update(kuvia=int(kay.sum()),irtoaa=float(np.median(irr)) if irr else 0.,kasia=int(T.get('kasia_',0)),irtia=int(((Ka>=0)&(Ka<=.5)).sum())); return A,Rk,pr,T,Ka,Sg,Ti&(W>0),Nk
w360=lambda x:(np.asarray(x)+180)%360-180
@laki.nb.njit(cache=True)
def _valikierto(w1,s1,w2,s2,v1,v2,T,C,p,q):
    """kiertymä (astetta) ajassa T: todennäköisin hidastuminen, kun päiden kierteet on mitattu w1 +- s1 ja w2 +- s2 ja mallin voimakkuus vaihtelee heitoittain 35 %"""
    a=v1**1.25; b=v2**1.25; N=30; h=T/N; best=1e18; bt=0.
    for ik in range(36):
        k=.1*ik
        for iw in range(-8,9):
            w0=w1+.3*iw*s1
            if w0<=0: continue
            w=w0; th=0.
            for j in range(N):
                f1=k*laki.f_(w,(a+(b-a)*j/N)**.8,C,p,q); x=max(w-h*f1,0.); y=max(w-h*(f1+k*laki.f_(x,(a+(b-a)*(j+1)/N)**.8,C,p,q))/2,0.); th+=h*(w+y)/2; w=y
            e=((w0-w1)/s1)**2+((w-w2)/s2)**2+((k-1.)/.35)**2
            if e<best: best=e; bt=th
    return bt
ALKU_KULMA,ALKU_HAJ=42.,35.          # kierteen alussa kahva on tyypillisesti 42° pyörimissuunnan vastaisella puolella heittosuunnasta (543 heittoa)
def suunnat(D,pelit,A,L,verkko=None,paatos=None):
    """Kahvan suunta koko kierroksella. Kulma leikkeessä: 90° = leikkeen yläreunaan eli oman pään hackiin päin.
      heittopää: kierteen alussa kahvan heittäjän puoleinen pää osoittaa heittäjään päin +-90° (käyttäjän sääntö); siitä eteenpäin käyrä
      kaukopää:  kulma = heittopään kulma + 180° (kamera katsoo vastakkaiseen suuntaan) + kiertymä matkalla; matkan kiertymä hidastumismallista, joka sovitetaan kummankin pään kierteeseen
    Palauttaa kuvittain täyden kulman (0...360) ja todennäköisyyden, että se on oikein päin (0,5 = ei tiedetä), sekä tilaston. Heitot, joissa puolikierros jää epävarmaksi, saavat 0,5.
    paatos = {} opetuksessa: kaukopään suunta opetetaan vasta, kun verkko (joka ei ole nähnyt tuon heiton kaukopäätä suunnan opetuksessa) ja malli ovat samaa mieltä; päätös säilyy kierrokselta toiselle.
    verkko = (log-suhde kuvittain annetulle täydelle kulmalle, varma lukema). Yksimielinen verkko ratkaisee heitot, joissa malli on epävarma; jos varma malli ja yksimielinen verkko ovat eri mieltä, heitto jää pois."""
    N=len(D.t); F=A.astype(np.float64)%180; Pb=np.full(N,.5); par=[]; T=dict(lahi=0,lukittu=0,varmoja=0,verkolta=0,ristissa=0)
    gs=lambda d,s:np.exp(-.5*(d/s)**2); D.suunta={}
    for (g,h),q in D.heitot.items():
        if g not in pelit: continue
        i=q.get('n'); K=D.kayra.get(i) if i is not None else None
        if K is not None:
            z=D.vali(i); tn=D.t[z]; th=K['th']; om=K['om']; ti=D.meta[i]['ti']; tr=K['ta'] if K['selva'] else min(K['ta'],ti-.35); a0=float(np.interp(tr,tn,th)) if tr>=tn[0] else float(th[0]-om*(tn[0]-tr)); m,hj=(-np.sign(om)*ALKU_KULMA,ALKU_HAJ) if abs(om)>=15 else (0.,50.)
            d=float(w360(a0-90-m)); c=abs(d)>90; d=float(w360(d+180)) if c else d; p=(.99*gs(d,hj)+.005*(gs(d,hj)+gs(180-abs(d),hj)))/(gs(d,hj)+gs(180-abs(d),hj)); full=th+180*c; x=np.arange(z.start,z.stop); free=tn>=K['ta']; a00=a0+180*c
            F[x[free]]=full[free]%360; ka=A[x]%180; ka=ka+180*(abs(w360(ka-a00))>90); F[x[~free]]=ka[~free]; Pb[x]=p; T['lahi']+=1; D.suunta[i]=dict(c=c,p=p,full=full)
        j=q.get('f'); Kf=D.kayra.get(j) if j is not None else None
        if K is None or Kf is None or np.sign(K['om'])!=np.sign(Kf['om']) or Kf['zo'].sum()<5 or K['zo'].sum()<5: continue
        y=D.vali(j); tf=D.t[y]; a_=np.nonzero(K['zo'])[0][-1]; b_=np.nonzero(Kf['zo'])[0][0]; dT=float(tf[b_]-tn[a_]); der=lambda th,t,k:abs(float((th[min(k+3,len(t)-1)]-th[max(k-3,0)])/max(t[min(k+3,len(t)-1)]-t[max(k-3,0)],1e-3)))
        if not 1<dT<40: continue
        w1,w2=der(K['th'],tn,a_),der(Kf['th'],tf,b_); w1=max(w1+(K['oma'][0]-abs(K['om']) if K['oma'] else 0.),1.); kier=np.sign(K['om'])*_valikierto(w1,float(np.sqrt(K['var'])),w2,float(np.sqrt(Kf['var'])),max(float(D.v[z][a_]),.15),max(float(D.v[y][b_]),.1),dT,*L); ero=float(w360(Kf['th'][b_]-(D.suunta[i]['full'][a_]+180+kier))); par.append((i,j,g,ero,dT/2*np.sqrt(K['var']+Kf['var'])*(1+.02*max(w1-w2,0)),D.suunta[i]['p'],abs(kier)))
    if len(par)>=20:                                                                         # epävarmuuden kerroin, yllätysten osuus ja pelikohtainen keskikohta itse aineistosta (180° jaksolla, joten suuntaa ei tarvita)
        e=np.array([x[3] for x in par]); S=np.array([x[4] for x in par]); g=np.array([x[2].replace('_b','') for x in par]); e2=(e+90)%180-90; mu=np.zeros(len(e))
        for k in np.unique(g): q_=g==k; zz=np.exp(2j*np.radians(e2[q_])).sum(); mu[q_]=np.degrees(np.angle(zz))/2*q_.sum()/(q_.sum()+10)
        f2=lambda x,s:sum(gs(x+180*m,s) for m in range(-3,4))/s/2.5066; best=(1e18,1.,.1)
        for k in np.arange(.6,2.01,.05):
            for w in(.01,.03,.06,.1,.15,.2,.3): b=-np.log((1-w)*f2((e2-mu+90)%180-90,k*S)+w/180).sum(); best=min(best,(b,k,w))
        _,k,w=best; x=w360(e-mu); f1=lambda x,s:sum(gs(x+360*m,s) for m in(-1,0,1))/s/2.5066; P0,P1=(1-w)*f1(x,k*S)+w/360,(1-w)*f1(w360(x+180),k*S)+w/360; T.update(kerroin=float(k),yllatyksia=float(w),hajonta=float(np.median(k*S)))
        for (i,j,_,_,_,pn,kier),u0,u1 in zip(par,P0,P1):
            pl=u0/(u0+u1); c=pl<.5; pl=max(pl,1-pl); p=pn*pl+(1-pn)*(1-pl); full=D.kayra[j]['th']+180*c; D.suunta[j]=dict(c=bool(c),p=p,full=full,pl=pl,kier=kier)
            y=D.vali(j); T['lukittu']+=1; T['varmoja']+=int(p>.9); F[y]=full%360; Pb[y]=p if p>.85 else .5
    if paatos is not None:
        for j,K in D.kayra.items():
            if D.meta[j]['paa']!='f': continue
            y=D.vali(j); S_=D.suunta.get(j); full=S_['full'] if S_ else K['th']; p0=S_['p'] if S_ else .5; Pb[y]=.5
            if j not in paatos and verkko is not None:
                u=K['zo']&verkko[1][y]; lo=verkko[0](y,full)[u]
                if len(lo)>=8:
                    o=(lo>0).mean(); m=lo.mean(); yksi=max(o,1-o)>=.9 and abs(m)>1.5
                    if p0>.85 and o>=.75 and m>.7: paatos[j]=(full[0]%360,.99); T['samaa']=T.get('samaa',0)+1
                    elif yksi and p0<=.85: paatos[j]=((full[0]+180*(m<0))%360,.97); T['verkolta']+=1
                    elif p0>.85 and m<-.7: T['ristissa']+=1
            if j in paatos: c=abs(w360(K['th'][0]-paatos[j][0]))>90; F[y]=(K['th']+180*c)%360; Pb[y]=paatos[j][1]
    return (F%360).astype(np.float32),Pb.astype(np.float32),T
def kasihetki(t,q):
    """Irrotushetki käden todennäköisyyksistä: sarjaan sovitetaan laskeva S-käyrä (ylä- ja alataso vapaat) -> (hetki, selitysaste)"""
    if len(t)<12: return np.nan,0.
    b=(1e9,np.nan); n=len(t)
    for w in(.04,.08,.15,.25):
        for a in np.arange(t[0]+.1,t[-1]-.3,.04):
            s_=1/(1+np.exp(np.clip((t-a)/w,-30,30))); m=s_-s_.mean(); k=(m*q).sum()/max((m*m).sum(),1e-9)
            if k<=0: continue
            e=((q-q.mean()-k*m)**2).sum()
            if e<b[0]: b=(e,a)
    return float(b[1]),float(1-b[0]/max(((q-q.mean())**2).sum(),1e-9))
def arvio(D,O,p,L):
    """Päiden sopu: heittopään ja kaukopään kierre mitataan erikseen, malli yhdistää. tyyp / ka / yli25 kuten ohjelmassa (vain kuvat, joista verkko on varma).
    pisteet = vertailuluku verkkojen välille: samat kuvat kaikille (irrotusarviosta eteenpäin, vauhti > 0,1 m/s), joten verkko ei hyödy siitä, että se jättää vaikeat kuvat lukematta. Pienempi on parempi."""
    al,mm=lukemat(p); I,t,v,a,w,H,pid=D.taulukot(O,al,mm); o=np.empty((len(I),7)); laki.kaikki(I,t,v,a,w,H,*L,o); e=abs(o[:,6]-o[:,3]) if len(I) else np.array([99.]); o=o if len(I) else np.ones((1,7)); r=dict(n=len(I),puuttuu=len(O)-len(I),tyyp=float(np.median(e)),ka=float(np.minimum(e,40).mean()),yli25=float(np.mean(e>.25*o[:,3])))
    I,t,v,a,w,H,_=D.taulukot(O,al,np.ones_like(mm),0.); o=np.empty((len(I),7)); laki.kaikki(I,t,v,a,w,H,*L,o); r['pisteet']=float(laki.tavoite(o).mean()); return r
def paivita_laki(D,O,p,x0,rng,n=700,askelia=70):
    al,mm=lukemat(p); O=[O[i] for i in rng.permutation(len(O))[:n]]; T=D.taulukot(O,al,mm); return laki.sovita(*T[:6],x0=x0,askelia=askelia)[0] if len(T[0])>=30 else x0
