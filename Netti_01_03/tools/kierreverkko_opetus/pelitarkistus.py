"""Uuden pelin laatu ja tahdistus: matka / aika vs vauhdit (väärä kivi tai kameroiden aikaero), kiveä seuraavien sarjojen osuus. python3 pelitarkistus.py id1,id2"""
import sys; sys.path[:0]=['/home/claude/tyo','/home/claude/tyo/app']; import mittaa as m,numpy as np,kierreverkko as K,cv2
for v in sys.argv[1].split(','):
    d=m.lataa('Turku_'+v); R=[]; nn=nf=0; kuvia=[]
    for h,n,f in m.jarjesta(d):
        nn+=n is not None; nf+=f is not None
        if n is None or f is None: continue
        o=lambda s,i:s[i][s['ulk']<.5]
        tn,Yn,tf,Yf=o(n,'t'),o(n,'Y'),o(f,'t'),o(f,'Y')
        if len(tn)<12 or len(tf)<12: continue
        vn,vf=K.vauhti(tn,Yn),K.vauhti(tf,Yf); a,b=tn[-1],tf[0]; dist=(3474.72-Yn[-1]-Yf[0])/100; vo=(np.median(vn[-8:])+np.median(vf[:8]))/2; R.append((dist/vo-(b-a),h['puoli'],h['vari'],h['tunnus']))
        kuvia.append(np.hstack([s['kuvat'][i][28:84,28:84] for s in(n,f) for i in np.linspace(len(s['t'])//2,len(s['t'])-1,6).astype(int)]))
    e=np.array([r[0] for r in R]); print(v,'heittoja',len(d['heitot']),'lähi',nn,'kauko',nf,'| aikaero s: kaikki',np.round(np.median(e),2) if len(e) else None,'hajonta',np.round(1.48*np.median(abs(e-np.median(e))),2) if len(e) else None,{p:(round(float(np.median([r[0] for r in R if r[1]==p])),2),sum(r[1]==p for r in R)) for p in {r[1] for r in R}},'yli 2 s:',int((abs(e)>2).sum()))
    if kuvia: cv2.imwrite(f'/tmp/peli_{v}.png',np.vstack(kuvia[:14]))
