"""Kuten g4.py, mutta kuvat levylle (memmap): kaikki pelit mahtuvat muistiin. python3 g5.py alku ulos askel nimi:opettaja,... siemen"""
import numpy as np,pseudo as ps,opeta as op,sys,pickle,gc,os
alku,ulos,askel,nimet=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4].split(','); siemen=int(sys.argv[5]) if len(sys.argv)>5 else 4
M=[]; f=open(ulos+'_K.bin','wb'); ns=0; nt=0
for x in nimet:
    n,w=x.split(':'); S=pickle.load(open(f'S_{n}_{w}.pkl','rb')); g=[s for s in S if ps.hyva(s)]
    print(n,{q:(sum(s['paa']==q for s in S),sum(s['paa']==q for s in g)) for q in 'nf'},flush=True)
    for s in g:
        assert s['K'].shape[1:]==(80,80,3); s['K'].tofile(f); M.append((s['kulma'],np.full(s['n'],ns),np.array(['H'+s['paa']]*s['n']),s['res'],s['luot'])); ns+=1; nt+=s['n']
    del S,g; gc.collect()
f.close(); K=np.memmap(ulos+'_K.bin',np.uint8,'r',shape=(nt,80,80,3)); a,se,do,r,lu=(np.concatenate([m[i] for m in M]) for i in range(5)); pa=np.where((abs(r)>25)&(lu>.6),.15,1.)
print('ruutuja',nt,{str(d):int((do==d).sum()) for d in set(do)},'sarjoja',ns,flush=True)
h=np.load('/home/claude/kivenseuranta/Netti_01_01/kierre_validointi/kulmaverkko_ihmisen_ruudut.npz'); ihm=(np.stack([np.pad(x,((12,12),(12,12),(0,0)),mode='edge') for x in h['tiles']]),h['kulma'])
Q=op.opeta(K,a,np.full(nt,3.5),se,do,askelta=askel,lr=6e-4,B=96,paino=pa,ihm=ihm,alku=dict(np.load(alku+'.npz')),ihm_osuus=.05,siemen=siemen); np.savez(ulos+'.npz',**Q); os.remove(ulos+'_K.bin')
