"""Kuten opeta3.py, mutta vapaan kahvan alku haetaan heittokohtaisesti (osa pelaajista irrottaa aikaisin): python3 opeta4.py opettaja alku ulos askel B peli1,peli2,...
Heittopää: kiertorata (kierre kaukopäästä) jatketaan taaksepäin; kahva on vapaa niin pitkään kuin verkon y1 (ei "en näe" -opetusta) lukemat osuvat radalle. Positiiviset siitä alkaen, "en näe kahvaa" vain selvästi sitä ennen."""
import sys; sys.path[:0]=['/home/claude/tyo','/home/claude/tyo/app']
import numpy as np,os,pickle,gc,time,opeta as op,mittaa as m,pseudo as ps,harha2 as ha
import koe_ikkuna as ki; from koe_ikkuna import C; import kierreverkko as K
from opeta3 import mittaa,rata
KN={'5hqF':'Turku_5hqF'}; KUL=K.ku.KUL; LAPI=dict(np.load('y1.npz'))
def luot(p): return np.sort(p,1)[:,-7:].sum(1)
def sarjat(n,etu=2.6):
    d=m.lataa(KN.get(n,n)); O=[]; tur=n.startswith('Turku')
    for h,a,b in m.jarjesta(d):
        v=h.get('v') or {}; suunta=0
        if v.get('liuku_a') is not None and v.get('liuku_b') is not None: x=v['liuku_a']+v['liuku_b']*3474.72; suunta=int(np.sign(x)) if abs(x)>=60 else 0
        for q,s in(('n',a),('f',b)):
            if s is None or len(s['t'])<8 or (q=='n' and s.get('t_irr') is None): continue
            o=np.asarray(s['ulk'])<.3; t=np.asarray(s['t'])
            if q=='n': o&=t>=s['t_irr']-etu
            if o.sum()<8: continue
            KK,Y=ps.keskita(s); j=np.where(o)[0]; j=j[np.argsort(t[j])]
            if q=='f' and len(j)>90: j=j[np.unique(np.linspace(0,len(j)-1,90).astype(int))]
            r=dict(K=KK[j],t=t[j],Y=np.asarray(Y)[j],vari=s['vari'],h=h['tunnus'],paa=q,suunta=suunta,ti=s.get('t_irr'),peli=n)
            r['kivi']=q=='n' or tur or ps.on_kivi(r); O.append(r)
    return O
def osa(s,g): return dict(s,**{k:s[k][g] for k in('K','t','Y','p')})
def vapaa(s,th,ok):
    """Hetki, josta alkaen kahva on vapaa: lukemat radalla. Lähdetään sarjan lopusta taaksepäin."""
    t=s['t']; e=abs((KUL[s['p1'].argmax(1)]-th+90)%180-90)<16; al=None
    for c in np.arange(t[-1]-.2,t[0]-.05,-.1):
        w=(t>=c-.15)&(t<c+.15)
        if w.sum()<4: 
            if al is None: continue
            break
        if e[w].mean()<.65:
            if al is None and c>t[-1]-.6: continue
            break
        al=c-.15
    return al,e
def merkitse(n,P,w):
    f=f'M4_{n}_{w}.pkl'
    if os.path.exists(f): return pickle.load(open(f,'rb'))
    S=sarjat(n); D={}; t0=time.time(); a=0
    q=np.concatenate([op.ennusta(P,np.concatenate([s['K'] for s in S[i:i+60]])) for i in range(0,len(S),60)])
    for s in S: s['p']=q[a:a+len(s['t'])]; a+=len(s['t']); D.setdefault(s['h'],{})[s['paa']]=s
    N=[s for s in S if s['paa']=='n']; a=0
    if N:
        q=np.concatenate([op.ennusta(LAPI,np.concatenate([s['K'] for s in N[i:i+60]])) for i in range(0,len(N),60)])
        for s in N: s['p1']=q[a:a+len(s['t'])]; a+=len(s['t'])
    G=[]; Q=[]; kiel=[]; hyl=0; dm='T' if n.startswith('Turku') else 'H'
    for h,q in D.items():
        r=None
        if 'f' in q:
            b=q['f']
            if not b['kivi']: kiel.append(b['K'][::max(1,len(b['K'])//14)]); continue
            r=mittaa(b)
            if 'virhe' in r or not r['varma'] or (b['suunta'] and b['suunta']!=int(np.sign(r['omega_deg_s']))): r=None; hyl+=1
            else: G.append((b,r['theta0_deg']+rata(b,r['omega_ml_deg_s'],r['t_keski']),'f'))
        if 'n' not in q: continue
        c=q['n']; g=c['t']>=c['ti']
        if g.sum()<8: continue
        x=mittaa(osa(c,g))
        if 'virhe' in x: continue
        if r is None:
            if x['varma'] and abs(x['omega_deg_s'])>=25: Q.append((c,g,x['omega_ml_deg_s'],x['t_keski'],0))      # vain kielteiset
            continue
        dt=r['t_keski']-x['t_keski']; v1,v2=x['vauhti'],r['vauhti']
        if dt<=0: continue
        mat=(3474.72-np.interp(x['t_keski'],c['t'],c['Y'])-np.interp(r['t_keski'],b['t'],b['Y']))/100
        if not .8<mat/dt/((v1+v2)/2)<1.25: hyl+=1; continue
        iv=np.log(v1/v2)/((v1-v2)/dt) if abs(v1-v2)>.05 else dt/v1; Q.append((c,g,float(np.sign(r['omega_deg_s'])*ha.ylos(r['omega_deg_s'],iv)),x['t_keski'],1))
    A=[(c['t'][g],c['p'][g],c['Y'][g],om,ref) for c,g,om,ref,k in Q if k]; b=np.zeros(12)
    if len(A)>=10: b=ha.radat(A)[0]
    B=ha.B; fb=lambda th:np.interp(th%180,np.r_[B[:-1]+7.5-180,B[:-1]+7.5,B[:-1]+7.5+180],np.r_[b,b,b]); nn=0; ai=[]; lisa=0
    for c,g,om,ref,k in Q:
        a=KUL[c['p'].argmax(1)]; g=g&(luot(c['p'])>.5)
        if g.sum()<8: continue
        x=rata(c,om,ref); th=np.degrees(np.angle(np.exp(2j*np.radians(a-x))[g].mean())/2)+x
        for _ in range(4): e=(a-fb(th)-th+90)%180-90; th=th+np.median(e[g])
        e=(a-fb(th)-th+90)%180-90
        if not(np.median(abs(e[g]))<7 and (abs(e[g])<15).mean()>.6): continue
        if abs(om)>=25:
            al,osuu=vapaa(c,th,g)
            if al is None: continue
            j=np.where((c['t']<al-.35)&(c['t']>al-2.6)&~osuu)[0]
            if len(j)>=4: kiel.append(c['K'][j[np.unique(np.linspace(0,len(j)-1,14).astype(int))]])
        else: al=c['ti']
        if k:
            z=c['t']>=al; lisa+=int((z&(c['t']<c['ti'])).sum()); ai.append(al-c['ti']); s=osa(c,z); G.append((s,th[z],'n')); nn+=1
    O=[]
    for s,th,q in G:
        a=KUL[s['p'].argmax(1)]; r=(a-(fb(th) if q=='n' else 0)-th+90)%180-90; O.append((s['K'],(th%180).astype(np.float32),np.where((abs(r)>25)&(luot(s['p'])>.6),.15,1.).astype(np.float32),dm+q))
    print(f'{n}: sarjoja {len(S)}, kauko {sum(q=="f" for _,_,q in G)}, lähi {nn}, hylätty {hyl}, kielteisiä {len(kiel)}/{sum(map(len,kiel))}, vapaa ennen t_irr med {np.median(ai) if ai else 0:.2f} s, lisäkuvia {lisa}, harha '+' '.join('%+.0f'%x for x in b)+f' ({time.time()-t0:.0f} s)',flush=True); pickle.dump((O,kiel),open(f,'wb'),protocol=4); return O,kiel
if __name__=='__main__':
    opett,alku,ulos,askel,BB,nimet=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]),sys.argv[6].split(',')
    P=dict(np.load(opett+'.npz')); f=open(ulos+'_K.bin','wb'); M=[]; ns=nt=0
    for n in nimet:
        O,kiel=merkitse(n,P,opett); kd='T' if n.startswith('Turku') else 'H'
        for K_,a,pa,dom in O: K_.tofile(f); M.append((a,np.full(len(a),ns),np.array([dom]*len(a)),pa,np.full(len(a),3.5))); ns+=1; nt+=len(a)
        for K_ in kiel: np.ascontiguousarray(K_).tofile(f); M.append((np.zeros(len(K_)),np.full(len(K_),ns),np.array([kd+'x']*len(K_)),np.full(len(K_),.5),np.full(len(K_),1e6))); ns+=1; nt+=len(K_)
        del O,kiel; gc.collect()
    f.close(); K_=np.memmap(ulos+'_K.bin',np.uint8,'r',shape=(nt,80,80,3)); a,se,do,pa,sg=(np.concatenate([x[i] for x in M]) for i in range(5)); print('ruutuja',{str(d):int((do==d).sum()) for d in set(do)},'sarjoja',ns,flush=True)
    h=np.load('/home/claude/kivenseuranta/Netti_01_01/kierre_validointi/kulmaverkko_ihmisen_ruudut.npz'); ihm=(np.stack([np.pad(x,((12,12),(12,12),(0,0)),mode='edge') for x in h['tiles']]),h['kulma'])
    X=op.opeta(K_,a,sg,se,do,askelta=askel,lr=6e-4,B=BB,paino=pa,ihm=ihm,alku=dict(np.load(alku+'.npz')),ihm_osuus=.05,siemen=11); np.savez(ulos+'.npz',**X)
