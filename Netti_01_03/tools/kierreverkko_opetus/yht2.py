"""Yhteinen verkko + kielteiset esimerkit ("en näe kahvaa" = tasajakauma). python3 yht2.py alku ulos askel turku_opettaja hyv1:opettaja,... turku1,turku2 [testiraja THeE] [B]"""
import numpy as np,pseudo as ps,opeta as op,sys,pickle,gc,os,ankkuri as an,rata2 as r2,pandas as pd
alku,ulos,askel,topet,hyv,tur=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4],sys.argv[5].split(','),sys.argv[6].split(','); traja=float(sys.argv[7]) if len(sys.argv)>7 else 1e9
f=open(ulos+'_K.bin','wb'); M=[]; ns=nt=0; HN=[]; import kielteiset as ki
def lisaa(s,kul,res,dom):
    global ns,nt
    assert s['K'].shape[1:]==(80,80,3); s['K'].tofile(f); M.append((kul,np.full(len(kul),ns),np.array([dom]*len(kul)),res,s['luot'])); ns+=1; nt+=len(kul)
for x in hyv:
    n,w=x.split(':'); HN.append(n); S=pickle.load(open(f'S_{n}_{w}.pkl','rb')); g=[s for s in S if ps.hyva(s)]; [lisaa(s,s['kulma'],s['res'],'H'+s['paa']) for s in g]; print(n,len(g),flush=True); del S,g; gc.collect()
P=dict(np.load(topet+'.npz')); nyt=op.NORMI; op.NORMI=os.environ.get('TEKIJA_NORMI','0')=='1'; S,o=an.hae(P,P,tur,raja_f=(7.5,.65,2.)); VA=set(pd.read_pickle('vaarat.pkl').query('vaara').h) if 'Turku_U' in tur else set()
pois=lambda s:s['peli']=='Turku_U' and (s['hog1']>=traja or not s['hog1']==s['hog1']); vaara=lambda s:s['peli']=='Turku_U' and s['h'] in VA; ank=set(); vm=lambda K: float(np.mean((K[:,30:,20:60].max(-1).astype(int)-K[:,30:,20:60].min(-1))>90)); n0=ns
for s in S:
    if s['paa']=='f' and s['med']<8 and s['inl']>.6 and s['T']>1.5 and vm(s['K'])>.08 and not pois(s) and not vaara(s): lisaa(s,s['kulma'],s['res'],'Tf')
for n,ff,om0 in o:
    if pois(n) or vaara(n): continue
    ta=r2.tau(n['t'],r2.nopeus(n['t'],n['Y']),ps.C,ref=n['ref']); om,th,J=an.lahi_ankkurilla(n['p'],n['t'],ta,om0); kul=(th+om*ta)%180; r=(r2.KUL[n['p'].argmax(1)]-kul+90)%180-90; w=n['luot']>.5; med=np.median(abs(r[w])) if w.sum()>4 else 99; ank.add((n['peli'],n['h']))
    if med<9.5: lisaa(n,kul,r,'Tn')
for s in S:
    if s['paa']=='n' and not pois(s) and (s['peli'],s['h']) not in ank and s['med']<4 and s['inl']>=.85 and s['nw']>=12 and s['T']>=.8 and vm(s['K'])>.08: lisaa(s,s['kulma'],s['res'],'Tn')
KN={'Turku_5hqF':'Turku_5hqF','5hqF':'Turku_5hqF'}; nk=ns
for n in HN+tur:
    for K_,nimi,h,laji in ki.keraa(KN.get(n,n),raja=traja if n=='Turku_U' else None):
        if laji=='väärä' and nimi=='Turku_U' and traja<1e8 and h>=100000: continue
        if K_.shape[1:]!=(80,80,3): continue
        K_.tofile(f); M.append((np.full(len(K_),np.nan),np.full(len(K_),ns),np.array([('T' if n.startswith('Turku') else 'H')+'x']*len(K_)),np.zeros(len(K_)),np.zeros(len(K_)))); ns+=1; nt+=len(K_)
print('kielteisiä sarjoja',ns-nk,flush=True)
f.close(); K=np.memmap(ulos+'_K.bin',np.uint8,'r',shape=(nt,80,80,3)); a,se,do,r,lu=(np.concatenate([m[i] for m in M]) for i in range(5)); pa=np.where((abs(r)>25)&(lu>.6),.15,1.); kiel=np.isnan(a); a=np.where(kiel,0.,a); sg=np.where(kiel,1e6,3.5); pa=np.where(kiel,.5,pa); print('Turku sarjoja',ns-n0,'ruutuja',{str(d):int((do==d).sum()) for d in set(do)},'sarjoja',ns,flush=True)
h=np.load('/home/claude/kivenseuranta/Netti_01_01/kierre_validointi/kulmaverkko_ihmisen_ruudut.npz'); ihm=(np.stack([np.pad(x,((12,12),(12,12),(0,0)),mode='edge') for x in h['tiles']]),h['kulma'])
op.NORMI=nyt
Q=op.opeta(K,a,sg,se,do,askelta=askel,lr=6e-4,B=int(sys.argv[8]) if len(sys.argv)>8 else 96,paino=pa,ihm=ihm,alku=dict(np.load(alku+'.npz')),ihm_osuus=.05,siemen=5); np.savez(ulos+'.npz',**Q); os.remove(ulos+'_K.bin')
