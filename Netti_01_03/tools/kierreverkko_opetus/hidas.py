import sys; sys.path[:0]=['/home/claude/tyo','/home/claude/tyo/app']; import arvio4 as A,kierreverkko as K,numpy as np
for n in sys.argv[2].split(','):
    for nm,p,h in(('ennen',0,0),('pysähtyneet pois',8,0),('+ hidas varma',8,4.)):
        K.PYSAHTYNYT_CM,K.HIDAS_SD=p,h; D=A.data(sys.argv[1],n); f=[A.mit(s,True,0) for (h_,q),s in D.items() if q=='f']; e=float(sys.argv[3]); t=A.taulu(sys.argv[1],n,e,{}); v=t[t.va&t.vf]; vf=[r for r in f if r is not None and r['varma']]; print(f'{n:11s} {nm:17s} kauko varmoja {len(vf)}/{len(f)} | parit varmat {A.luku(v)} | kaikki {A.luku(t)}',flush=True)
