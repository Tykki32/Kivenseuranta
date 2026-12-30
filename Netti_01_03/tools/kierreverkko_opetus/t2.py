import numpy as np,pseudo as ps,opeta as op,sys,ankkuri as an,rata2 as r2
teach,alku,ulos,askel,traja=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),float(sys.argv[5]); nimet=['Turku_N6','Turku_bLgm']
P=dict(np.load(teach+'.npz')); S,o=an.hae(P,P,nimet,raja_f=(7.5,.65,2.)); te=lambda s: s['peli']=='Turku_N6' and s['hog1']>=traja
G=[]
for s in S:
    if s['paa']=='f' and s['med']<8 and s['inl']>.6 and s['T']>1.5 and not te(s): G.append(s)
nf=len(G); hyl=0
for n,f,om0 in o:
    if te(n): continue
    ta=r2.tau(n['t'],r2.nopeus(n['t'],n['Y']),ps.C,ref=n['ref']); om,th,J=an.lahi_ankkurilla(n['p'],n['t'],ta,om0); kul=(th+om*ta)%180; r=(r2.KUL[n['p'].argmax(1)]-kul+90)%180-90; w=n['luot']>.5; med=np.median(abs(r[w])) if w.sum()>4 else 99
    if med<9.5: n=dict(n,kulma=kul,res=r,omega=om,med=med); G.append(n)
    else: hyl+=1
print('kauko',nf,'lahi',len(G)-nf,'hylatty',hyl,'lahi pun/kel',[sum(1 for s in G[nf:] if s['vari']==v) for v in('punainen','keltainen')],flush=True)
ps.RAJA=(99.,0.); ps.hyva=lambda s,**k:True; A=ps.aineisto(G); print('ruutuja',{str(d):int((A['dom']==d).sum()) for d in set(A['dom'])},flush=True)
Q=op.opeta(A['K'],A['a'],np.full(len(A['a']),4.),A['sarja'],A['dom'],askelta=askel,lr=6e-4,B=64,paino=A['paino'],alku=dict(np.load(alku+'.npz')),siemen=7); np.savez(ulos+'.npz',**Q)
