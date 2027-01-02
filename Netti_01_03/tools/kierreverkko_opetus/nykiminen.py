"""Nykiikö video: kiven etenemisen (Y) jäännös tasaisesta liikkeestä heittopäässä, cm. python3 nykiminen.py id1,id2"""
import sys; sys.path[:0]=['/home/claude/tyo','/home/claude/tyo/app']; import mittaa as m,numpy as np
for v in sys.argv[1].split(','):
    d=m.lataa('Turku_'+v); R=[];P=[]
    for h,n,f in m.jarjesta(d):
        if n is None: continue
        o=(n['ulk']<.3)&(n['t']>=n['t_irr']-.5); t,Y=np.asarray(n['t'])[o],np.asarray(n['Y'])[o]
        if len(t)<20: continue
        p=np.polyfit(t-t[0],Y,3); r=Y-np.polyval(p,t-t[0]); R.append(np.std(r)); dY=np.diff(Y)/np.diff(t); P.append(np.mean(dY<.35*np.median(dY)))
    print(f'{v}: sarjoja {len(R)}, jäännös cm mediaani {np.median(R):.1f} (90 % {np.percentile(R,90):.1f}), pysähtyneitä ruutuja {100*np.mean(P):.0f} %',flush=True)
