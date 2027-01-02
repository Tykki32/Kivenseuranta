"""Eri painot samoilla uuden pelin leikkeillä (112 px, tallennettu). python3 vertaa_painot.py w1,w2,..."""
import sys,types; sys.path.insert(0,'/home/claude/tyo'); sys.path.insert(0,'/home/claude/tyo/app'); sys.path.insert(0,'/home/claude/kivenseuranta/Netti_01_03')
import numpy as np,pandas as pd,pickle,os,vertaa_uusi as v,kierreverkko as K,tilasto_uusi as T
K.kv.kivi_asetus=lambda cam,n,o=None:True if n=='kahva_tumma' else o
NYT={}; K.leike=lambda cam,X,Y,roi,cx0,cy0,koko=56:((NYT['s']['kuvat'][roi] if koko==112 else NYT['s']['kuvat'][roi][28:84,28:84]),float(NYT['s']['ulk'][roi]))
def sarjat():
    S={}
    for k,_,q,s in v.lataa():
        if s is not None and ((k,q) not in S or len(s['t'])>len(S[k,q]['t'])): S[k,q]=s
    return S
def aja(S,w):
    f=f'/home/claude/tyo/uusi_{w}.pkl'
    if os.path.exists(f): return pickle.load(open(f,'rb'))
    tmp=f'/tmp/paino_{w}.npz'; os.system(f'cd /home/claude/tyo && python3 vie.py {w}.npz {tmp} >/dev/null'); K._VERKKO.clear(); K.PAINOT_MATALA=tmp; R={}
    for (k,q),s in S.items(): NYT['s']=s; hav=[(s['t'][i],s['f'][i],s['X'][i],s['Y'][i],i,0,0) for i in range(len(s['t']))]; r=K.arvioi(None,s['vari'],hav,s['t_irr'],kauko=q=='f'); R[k,q]={a:b for a,b in r.items() if a in('virhe','omega_deg_s','omega_sd_deg_s','varma','p_suunta','t_keski','jaannos_deg','sopivia','vauhti')}
    pickle.dump(R,open(f,'wb')); return R
def taulu(S,R,W):
    o=[]
    for k in sorted({k for k,_ in S}):
        if (k,'n') not in R or (k,'f') not in R or k in W: continue
        a,b=R[k,'n'],R[k,'f']
        if 'virhe' in a or 'virhe' in b: continue
        v1,v2=a['vauhti'],b['vauhti']; dt=b['t_keski']-a['t_keski']; iv=np.log(v1/v2)/((v1-v2)/dt) if abs(v1-v2)>.05 else dt/v1; o.append((k,a['omega_deg_s'],b['omega_deg_s'],iv,a['varma'] and b['varma'],a['jaannos_deg'],b['jaannos_deg'],a['varma'],b['varma']))
    return pd.DataFrame(o,columns='h n f iv ok jn jf vn vf'.split())
if __name__=='__main__':
    S=sarjat(); X=pd.read_pickle('/home/claude/tyo/vaarat.pkl'); W=set(X[X.vaara].h); D={}
    for w in sys.argv[1].split(','):
        R=aja(S,w); t=taulu(S,R,W); D[w]=t.set_index('h'); print(f'== {w}: varmoja lähi {sum(r.get("varma",False) for (k,q),r in R.items() if q=="n")}/{sum(q=="n" for _,q in R)}, kauko oikeat {int(t.vf.sum())}/{len(t)}, väärät kohteet varmoja {sum(R[k,"f"].get("varma",False) for k in W)}, jäännös lähi {t.jn.median():.1f} kauko {t.jf.median():.1f}'); T.til(t.n.values,t.f.values,t.iv.values,'kaikki oikeat kivet'); q=t[t.ok]; T.til(q.n.values,q.f.values,q.iv.values,'varmat molemmissa')
    ws=list(D); 
    if len(ws)>1:
        ix=D[ws[0]].index
        for w in ws[1:]: ix=ix.intersection(D[w].index)
        E={w:np.minimum(np.where(np.sign(D[w].loc[ix].n)==np.sign(D[w].loc[ix].f),abs(K.kierre_myohemmin(D[w].loc[ix].n.values,D[w].loc[ix].iv.values)-abs(D[w].loc[ix].f.values)),60),60) for w in ws}; rng=np.random.default_rng(0)
        for w in ws[1:]: d=E[ws[0]]-E[w]; b=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(3000)]; print(f'keskivirhe {ws[0]} {E[ws[0]].mean():.1f} vs {w} {E[w].mean():.1f} °/s, ero {d.mean():+.1f} (90 %: {np.percentile(b,5):+.1f}..{np.percentile(b,95):+.1f}), n {len(d)}')
