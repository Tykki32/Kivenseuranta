"""Ehdokkaat 'ei kivi' -merkintään: kaukopään (ja lähipään) sarjat, joissa kahvaa ei nähdä kääntymässä tasaisesti."""
import sys; sys.path[:0]=['/home/claude/tyo','/home/claude/tyo/app']; import numpy as np,opeta4 as o4,opeta as op,os,pickle,gc,varitut as v,kierreverkko as K
P=dict(np.load('z4.npz')); 
for n in sys.argv[1].split(','):
    f=f'EK_{n}.pkl'
    if os.path.exists(f): continue
    S=o4.sarjat(n); O=[]; fe=f'E5_{n}_z4.npy'
    if os.path.exists(fe) and len(np.load(fe,mmap_mode='r'))==sum(len(s['t']) for s in S): q=np.load(fe).astype(np.float32)
    else: q=np.concatenate([op.ennusta(P,np.concatenate([s['K'] for s in S[k:k+60]])) for k in range(0,len(S),60)])
    a=0
    for s in S:
        s['p']=q[a:a+len(s['t'])]; a+=len(s['t']); g=np.ones(len(s['t']),bool) if s['paa']=='f' else s['t']>=s['ti']-.3
        if g.sum()<8: continue
        c=o4.osa(s,g); r=o4.mittaa(c); hy=not('virhe' in r) and bool(r['varma']); j=np.unique(np.linspace(0,len(c['t'])-1,16).astype(int)); O.append(dict(peli=n,h=s['h'],paa=s['paa'],vari=s['vari'],varma=hy,luot=float((o4.luot(c['p'])>.5).mean()),om=r.get('omega_deg_s'),sop=r.get('sopivia'),n=len(c['t']),K=c['K'][j],l=o4.luot(c['p'])[j],Y=c['Y'][j],kel=v.piirre(c['K'][::max(1,len(c['K'])//40)])[0],pun=K.punaista(c['K'][:,12:68,12:68][::max(1,len(c['K'])//40)])))
    pickle.dump(O,open(f,'wb')); x=[o for o in O if o['paa']=='f']; print(n,'kauko',len(x),'epävarmoja',sum(not o['varma'] for o in x),'| lähi',len(O)-len(x),'epävarmoja',sum(not o['varma'] for o in O if o['paa']=='n'),flush=True); del S; gc.collect()
