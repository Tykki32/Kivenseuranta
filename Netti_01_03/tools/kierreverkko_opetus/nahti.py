import sys; sys.path[:0]=['/home/claude/tyo','/home/claude/tyo/app']; import arvio4 as A,kierreverkko as K,numpy as np,opeta4 as o4
KM=K.ku.lataa(A.PK)
def yht(n,w='z4',etu=.6):
    D=A.data(w,n); S={(s['h'],s['paa']):s for s in o4.sarjat(n,2.0)}; o={}
    for k,s in D.items():
        r=A.mit(s,k[1]=='f',etu); q=S[k]['K']; z=float(K.ku.kivi_luku(KM,q[np.unique(np.linspace(0,len(q)-1,16).astype(int))][:,12:68,12:68]).mean()); o[k]=(None if r is None else round(r['omega_deg_s']),bool(r and r['varma']),round(z,1),s['vari'][:3])
    return o
if __name__=='__main__':
    for n in sys.argv[1].split(','):
        o=yht(n); f=[v for k,v in o.items() if k[1]=='f']; l=[v for k,v in o.items() if k[1]=='n']; print(n,'lähi',len(l),'varmoja',sum(v[1] for v in l),'ei kivi',sum(v[2]<-1 for v in l),'| kauko',len(f),'ei kivi',sum(v[2]<-1 for v in f),'varmoja kiviä',sum(v[1] and v[2]>=-1 for v in f)); print('   ',{k[0]:v for k,v in o.items() if k[1]=='f' and (not v[1] or v[2]<-1)})
