import sys; sys.path[:0]=['/home/claude/tyo','/home/claude/tyo/app']; import mittaa as m,numpy as np
np.set_printoptions(suppress=True,linewidth=200)
for v in sys.argv[1].split(','):
    d=m.lataa(v); A=[]
    for h,n,f in m.jarjesta(d):
        if n is None or n.get('t_irr') is None: continue
        t,Y=np.asarray(n['t']),np.asarray(n['Y']); A.append((Y[0],np.interp(n['t_irr'],t,Y),Y[-1],n['t_irr']-t[0],t[-1]-n['t_irr']))
    A=np.array(A); print(f'{v:22s} n {len(A):3d} | alku Y '+str(np.percentile(A[:,0],[10,50,90]).round())+' | irrotus Y '+str(np.percentile(A[:,1],[5,25,50,75,95]).round())+f' | oletus(>=625) {np.mean(A[:,1]>=625):.0%} | irrotus = sarjan alku {np.mean(A[:,3]<.1):.0%} | ennen irr s {np.median(A[:,3]):.1f} jälkeen {np.median(A[:,4]):.1f}',flush=True)
