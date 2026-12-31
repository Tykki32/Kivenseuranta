"""Opetus kaukopäähän ankkuroiduilla merkinnöillä. python3 opeta3.py opettaja alku ulos askel B peli1,peli2,... [testiraja]
Kaukopää: oma kiertorata (varma mittaus). Heittopää: kierre TARKASTI kaukopäästä hidastumislailla; alkukulma harhakorjatusta lukemasta. Kielteiset: kielteiset.py."""
import sys; sys.path[:0]=['/home/claude/tyo','/home/claude/tyo/app']
import numpy as np,os,pickle,gc,time,opeta as op,mittaa as m,pseudo as ps,pandas as pd,kielteiset as kie,harha2 as ha
import koe_ikkuna as ki; from koe_ikkuna import C; import kierreverkko as K
HS={'Video1':'g3','Matarmaa':'g3','Saarelainen':'g3','Hakkinen':'g3','10':'g3','15':'g3','5hqF':'g1'}; KN={'5hqF':'Turku_5hqF'}; IRR={'Turku_N6':-.5}
def sarjat(n):
    """[(dict(K,t,Y,vari,h,paa))]; Hyvinkää valmiista leikkeistä, Turku raakaleikkeistä (kannen mukaan keskitettynä)."""
    O=[]
    if n in HS or not n.startswith('Turku'):
        f=f'S_{n}_{HS.get(n,"gF")}.pkl'
        for s in pickle.load(open(f,'rb')):
            if s['paa']=='f' and not ps.on_kivi(s): continue
            O.append(dict(K=s['K'],t=s['t'],Y=s['Y'],vari=s['vari'],h=s['h'],paa=s['paa']))
        return O
    d=m.lataa(n); W=set(pd.read_pickle('vaarat.pkl').query('vaara').h) if n=='Turku_U' else set()
    for h,a,b in m.jarjesta(d):
        v=h.get('v') or {}; suunta=0
        if v.get('liuku_a') is not None and v.get('liuku_b') is not None:
            x=v['liuku_a']+v['liuku_b']*3474.72; suunta=int(np.sign(x)) if abs(x)>=60 else 0
        for q,s in(('n',a),('f',b)):
            if s is None or len(s['t'])<8 or (q=='f' and h['tunnus'] in W): continue
            o=s['ulk']<.3
            if q=='n': o&=s['t']>=(s['t_irr'] or s['t'][0])+IRR.get(n,0.)
            if o.sum()<8: continue
            KK,Y=ps.keskita(s); j=np.where(o)[0]; j=j[np.argsort(s['t'][j])]
            O.append(dict(K=KK[j],t=np.asarray(s['t'])[j],Y=np.asarray(Y)[j],vari=s['vari'],h=h['tunnus'],paa=q,suunta=suunta,hog1=h['hog1_f']/d['fps'] if h['hog1_f'] else np.nan))
    return O
def mittaa(s):
    C['s']=dict(p=s['p']); i=range(len(s['t'])); return K.arvioi(None,s['vari'],[(s['t'][k],k,0.,s['Y'][k],k,0,0) for k in i],-1e9,kauko=s['paa']=='f')
def rata(s,om,ref): return K.kierreradat(s['t'],K.vauhti(s['t'],s['Y']),ref,np.array([om]))[0]
def merkitse(n,P,w,raja=1e9):
    f=f'M3_{n}_{w}.pkl'
    if os.path.exists(f): return pickle.load(open(f,'rb'))
    S=[s for s in sarjat(n) if not(s.get('hog1',0)==s.get('hog1',0) and s.get('hog1',0)>=raja)]; D={}; t0=time.time()
    for s in S:
        i=np.arange(len(s['t'])) if len(s['t'])<=90 else np.unique(np.linspace(0,len(s['t'])-1,90).astype(int))
        for k in('K','t','Y'): s[k]=s[k][i]
    q=np.concatenate([op.ennusta(P,np.concatenate([s['K'] for s in S[a:a+60]])) for a in range(0,len(S),60)]) if S else None; a=0
    for s in S: s['p']=q[a:a+len(s['t'])]; a+=len(s['t']); D.setdefault(s['h'],{})[s['paa']]=s
    G=[]; Q=[]; hyl=0
    for h,q in D.items():
        if 'f' not in q: continue
        b=q['f']; r=mittaa(b)
        if 'virhe' in r or not r['varma'] or (b.get('suunta') and b['suunta']!=int(np.sign(r['omega_deg_s']))): hyl+=1; continue
        th=r['theta0_deg']+rata(b,r['omega_ml_deg_s'],r['t_keski']); G.append((b,th,'f'))
        if 'n' not in q: continue
        c=q['n']; x=mittaa(c)
        if 'virhe' in x: continue
        dt=r['t_keski']-x['t_keski']; v1,v2=x['vauhti'],r['vauhti']
        if dt<=0: continue
        mat=(3474.72-np.interp(x['t_keski'],c['t'],c['Y'])-np.interp(r['t_keski'],b['t'],b['Y']))/100
        if not .8<mat/dt/((v1+v2)/2)<1.25: hyl+=1; continue        # eri kivi tai väärä aika
        iv=np.log(v1/v2)/((v1-v2)/dt) if abs(v1-v2)>.05 else dt/v1; om=float(np.sign(r['omega_deg_s'])*ha.ylos(r['omega_deg_s'],iv)); Q.append((c,om,x['t_keski']))
    b=np.zeros(12)
    if len(Q)>=10: b,cn,kn=ha.radat([(c['t'],c['p'],c['Y'],om,ref) for c,om,ref in Q])
    B=ha.B; fb=lambda th:np.interp(th%180,np.r_[B[:-1]+7.5-180,B[:-1]+7.5,B[:-1]+7.5+180],np.r_[b,b,b]); nn=0
    for c,om,ref in Q:
        lu=np.sort(c['p'],1)[:,-7:].sum(1); g=lu>.5
        if g.sum()<8: continue
        a=K.ku.KUL[c['p'].argmax(1)]; x=rata(c,om,ref); th=np.degrees(np.angle(np.exp(2j*np.radians(a-x))[g].mean())/2)+x
        for _ in range(4): r=(a-fb(th)-th+90)%180-90; th=th+np.median(r[g])
        r=(a-fb(th)-th+90)%180-90
        if np.median(abs(r[g]))<7 and (abs(r[g])<15).mean()>.6: G.append((c,th,'n')); nn+=1
    dm='T' if n.startswith('Turku') and n!='Turku_5hqF' else 'H'; O=[]
    for s,th,q in G:
        lu=np.sort(s['p'],1)[:,-7:].sum(1); a=K.ku.KUL[s['p'].argmax(1)]; r=(a-(fb(th) if q=='n' else 0)-th+90)%180-90; O.append((s['K'],(th%180).astype(np.float32),np.where((abs(r)>25)&(lu>.6),.15,1.).astype(np.float32),dm+q))
    print(f'{n}: sarjoja {len(S)}, kauko {sum(q=="f" for _,_,q in G)}, lähi {nn}/{len(Q)}, hylätty {hyl}, harha '+' '.join('%+.0f'%x for x in b)+f' ({time.time()-t0:.0f} s)',flush=True); pickle.dump(O,open(f,'wb'),protocol=4); return O
if __name__=='__main__':
    opett,alku,ulos,askel,B,nimet=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]),sys.argv[6].split(','); raja=float(sys.argv[7]) if len(sys.argv)>7 else 1e9
    P=dict(np.load(opett+'.npz')); f=open(ulos+'_K.bin','wb'); M=[]; ns=nt=0
    for n in nimet:
        r=raja if n=='Turku_U' else 1e9; O=merkitse(n,P,opett,r); kd='T' if n.startswith('Turku') else 'H'
        for K_,a,pa,dom in O: K_.tofile(f); M.append((a,np.full(len(a),ns),np.array([dom]*len(a)),pa,np.full(len(a),3.5))); ns+=1; nt+=len(a)
        for K_,nimi,h,laji in kie.keraa(KN.get(n,n),raja=r if n=='Turku_U' else None):
            if K_.shape[1:]!=(80,80,3): continue
            K_.tofile(f); M.append((np.zeros(len(K_)),np.full(len(K_),ns),np.array([kd+'x']*len(K_)),np.full(len(K_),.5),np.full(len(K_),1e6))); ns+=1; nt+=len(K_)
        del O; gc.collect()
    f.close(); K_=np.memmap(ulos+'_K.bin',np.uint8,'r',shape=(nt,80,80,3)); a,se,do,pa,sg=(np.concatenate([x[i] for x in M]) for i in range(5)); print('ruutuja',{str(d):int((do==d).sum()) for d in set(do)},'sarjoja',ns,flush=True)
    h=np.load('/home/claude/kivenseuranta/Netti_01_01/kierre_validointi/kulmaverkko_ihmisen_ruudut.npz'); ihm=(np.stack([np.pad(x,((12,12),(12,12),(0,0)),mode='edge') for x in h['tiles']]),h['kulma'])
    X=op.opeta(K_,a,sg,se,do,askelta=askel,lr=6e-4,B=B,paino=pa,ihm=ihm,alku=dict(np.load(alku+'.npz')),ihm_osuus=.05,siemen=7); np.savez(ulos+'.npz',**X)
