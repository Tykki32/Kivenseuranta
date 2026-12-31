"""Turku, kaikki aineisto: ankkuroidut heitot (kuten t2.py) + heittopään sarjat ilman kaukomittausta tiukalla rajalla. python3 t5.py opettaja alku ulos askel N6_testiraja"""
import numpy as np,pseudo as ps,opeta as op,sys,ankkuri as an,rata2 as r2
teach,alku,ulos,askel,traja=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),float(sys.argv[5]); nimet=sys.argv[6].split(',')
P=dict(np.load(teach+'.npz')); S,o=an.hae(P,P,nimet,raja_f=(7.5,.65,2.)); import pandas as pd
VA=set(pd.read_pickle('vaarat.pkl').query('vaara').h) if 'Turku_U' in nimet else set(); S=[s for s in S if not(s['peli']=='Turku_U' and s['paa']=='f' and s['h'] in VA)]; o=[x for x in o if not(x[0]['peli']=='Turku_U' and x[0]['h'] in VA)]
te=lambda s: s['peli']=='Turku_U' and s['hog1']>=traja   # testiosa: uuden pelin loppu
varimassa=lambda K: float(np.mean((K[:,30:,20:60].max(-1).astype(int)-K[:,30:,20:60].min(-1))>90))   # kahvan kannen värin osuus: hylkää väärät kohteet
G=[]; C={}
for s in S:
    if s['paa']=='f' and s['med']<8 and s['inl']>.6 and s['T']>1.5 and not te(s) and varimassa(s['K'])>.08: G.append(s); C[s['peli'],'f']=C.get((s['peli'],'f'),0)+1
ank=set()
for n,f,om0 in o:
    if te(n) or (n['peli']=='Turku_bLgm' and n['hog1']>900): continue   # halli2_bLgm: vasen kamera jää 900 s:sta alkaen jälkeen (kasvaa yli 6 minuuttiin), joten kaukopään kivi on eri heitosta
    ta=r2.tau(n['t'],r2.nopeus(n['t'],n['Y']),ps.C,ref=n['ref']); om,th,J=an.lahi_ankkurilla(n['p'],n['t'],ta,om0); kul=(th+om*ta)%180; r=(r2.KUL[n['p'].argmax(1)]-kul+90)%180-90; w=n['luot']>.5; med=np.median(abs(r[w])) if w.sum()>4 else 99
    ank.add((n['peli'],n['h']))
    if med<9.5: G.append(dict(n,kulma=kul,res=r,omega=om,med=med)); C[n['peli'],'n ankkuri']=C.get((n['peli'],'n ankkuri'),0)+1
for s in S:
    if s['paa']=='n' and not te(s) and (s['peli'],s['h']) not in ank and s['med']<4 and s['inl']>=.85 and s['nw']>=12 and s['T']>=.8 and varimassa(s['K'])>.08: G.append(s); C[s['peli'],'n yksin']=C.get((s['peli'],'n yksin'),0)+1
print(C,'sarjoja',len(G),flush=True)
ps.RAJA=(99.,0.); ps.hyva=lambda s,**k:True; A=ps.aineisto(G); print('ruutuja',{str(d):int((A['dom']==d).sum()) for d in set(A['dom'])},flush=True)
if askel: print("opetus",flush=True); Q=op.opeta(A['K'],A['a'],np.full(len(A['a']),4.),A['sarja'],A['dom'],askelta=askel,lr=6e-4,B=64,paino=A['paino'],alku=dict(np.load(alku+'.npz')),siemen=9); np.savez(ulos+'.npz',**Q)
