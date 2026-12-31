import sys; sys.path[:0]=['/home/claude/tyo','/home/claude/tyo/app']; import mittaa as m,numpy as np,kierreverkko as K,testi_jw as tj,koe_ikkuna as ki
d=m.lataa('Turku_jwE8m'); ta=tj.tahtays(ki.sarjat('Turku_jwE8m')); print('kestot s: koodi/verkko',[round(float(np.median([s[k]['kesto_s'] for s in d['leikkeet']])),2) for k in('koodi','verkko')])
for w in('koodi','verkko'):
    R=[];S=[0,0,0,0]
    for h,n,f in m.jarjesta(d):
        for q,s,i in(('n',n,0),('f',f,2)):
            if s is not None and 'virhe' not in s[w] and h['tunnus'] in ta and s[w].get('omega_deg_s') is not None: S[i]+=np.sign(s[w]['omega_deg_s'])==np.sign(ta[h['tunnus']]); S[i+1]+=1
        if n is None or f is None or 'virhe' in n[w] or 'virhe' in f[w]: continue
        a,b=n[w],f[w]; vv=n['verkko'],f['verkko']; va,vb=K.vauhti(n['t'],n['Y']),K.vauhti(f['t'],f['Y']); t1=a.get('t_keski') or n['t'].mean(); t2=b.get('t_keski') or f['t'].mean(); v1,v2=float(np.interp(t1,n['t'],va)),float(np.interp(t2,f['t'],vb)); dt=t2-t1; iv=np.log(v1/v2)/((v1-v2)/dt) if abs(v1-v2)>.05 else dt/v1
        R.append((h['tunnus'],a['omega_deg_s'],b['omega_deg_s'],iv,bool(a.get('varma')) and bool(b.get('varma')),bool(vv[0].get('varma')) and bool(vv[1].get('varma'))))
    R=np.array(R,float)
    for nm,g in(('verkko varma molemmissa',R[R[:,5]>0]),('kaikki',R),('oma varma',R[R[:,4]>0])):
        if len(g)<2: print(w,nm,len(g)); continue
        s=np.sign(g[:,1])==np.sign(g[:,2]); e=np.where(s,abs(K.kierre_myohemmin(g[:,1],g[:,3])-abs(g[:,2])),abs(g[:,1])+abs(g[:,2])); print(f'{w:7s} {nm:24s} n {len(g)} suunta eri {(~s).sum()} yli25 {np.mean(~s|(e>.25*abs(g[:,2]))):.0%} ero med {np.median(e):.1f}')
    print(w,'suunta tähtäykseen lähi %d/%d kauko %d/%d'%tuple(S))
