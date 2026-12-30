import numpy as np,pseudo as ps,opeta as op,sys,pickle
teach,ulos,askel,nimet=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4].split(','); P=dict(np.load(teach+'.npz')); G=[]
for n in nimet:
    S=ps.kasittele(P,[n]); g=[s for s in S if ps.hyva(s)]
    for s in g:
        s.pop('p'); 
        if s['peli']=='Turku_5hqF': s['peli']='Hyv_5hqF'
    print(n,{q:(sum(s['paa']==q for s in S),sum(s['paa']==q for s in g)) for q in 'nf'},flush=True); G+=g
A=ps.aineisto(G); print('ruutuja',{str(d):int((A['dom']==d).sum()) for d in set(A['dom'])},'sarjoja',len(G),flush=True)
h=np.load('/home/claude/kivenseuranta/Netti_01_01/kierre_validointi/kulmaverkko_ihmisen_ruudut.npz'); m=np.array([('Saarelainen' in nimet) or not str(x).startswith('Saarelainen') for x in h['heitto']]); ihm=(np.stack([np.pad(x,((12,12),(12,12),(0,0)),mode='edge') for x in h['tiles'][m]]),h['kulma'][m])
Q=op.opeta(A['K'],A['a'],A['s'],A['sarja'],A['dom'],askelta=askel,lr=6e-4,B=96,paino=A['paino'],ihm=ihm,alku=P,ihm_osuus=.05,siemen=3); np.savez(ulos+'.npz',**Q)
