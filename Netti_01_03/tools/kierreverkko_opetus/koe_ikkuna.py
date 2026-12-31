"""Heittopään ikkunan kokeet välimuistista: verkon jakaumat kerran, sovitus eri rajauksilla. python3 koe_ikkuna.py laske|koe paino peli"""
import sys; sys.path.insert(0,'/home/claude/tyo'); import vertaa_painot as vp,numpy as np,pandas as pd,pickle,os,kierreverkko as K,kulmaverkko as ku,mittaa as m
LM,EN=K._leikkeet_matala,ku.ennusta
def sarjat(peli):
    if peli=='U':
        S=vp.sarjat(); X=pd.read_pickle('vaarat.pkl'); W=set(X[X.vaara].h); return {k:s for k,s in S.items() if not(k[1]=='f' and k[0] in W)}
    d=m.lataa(peli); O={}
    for h,n,f in m.jarjesta(d):
        for q,s in(('n',n),('f',f)):
            if s is not None and len(s['t'])>=8: O[h['tunnus'],q]=dict(s,vari=h['vari'])
    return O
def laske(w,peli):
    f=f'valim_{w}_{peli}.pkl'
    if os.path.exists(f): return pickle.load(open(f,'rb'))
    S=sarjat(peli); tmp=f'/tmp/paino_{w}.npz'; os.system(f'python3 vie.py {w}.npz {tmp} >/dev/null'); K.PAINOT_MATALA=tmp; K._VERKKO.clear(); net=K.verkko(True); O={}
    for k,s in S.items():
        ti=s.get('t_irr'); ix=[i for i in range(len(s['t'])) if k[1]=='f' or ti is None or s['t'][i]>=ti]
        if len(ix)<8: continue
        vp.NYT['s']=s; hav=[(s['t'][i],s['f'][i],s['X'][i],s['Y'][i],i,0,0) for i in ix]; r=LM(None,s['vari'],s['t'][ix],s['X'][ix],s['Y'][ix],hav)
        if r is None: continue
        O[k]=dict(t=s['t'][ix],f=s['f'][ix],X=s['X'][ix],Y=np.asarray(r[1]),p=EN([net],np.array(r[0],np.uint8),kierrot=(0,)),t_irr=ti if ti is not None else s['t'][ix][0],vari=s['vari'])
    pickle.dump(O,open(f,'wb')); return O
C={}
K._leikkeet_matala=lambda cam,vari,t,X,Y,hav:([h[4] for h in hav],np.asarray(Y))
ku.ennusta=lambda nets,ix,kierrot=(0,):C['s']['p'][np.asarray(ix,int)]
K.np.array=np.array
def arvioi(s,kauko,alku=0.,loppu=0.,minimi=.6):
    C['s']=s; t=s['t']; a=t[0]+0 if kauko else min(max(t[0],s['t_irr']+alku),t[-1]-minimi); m_=(t>=a)&(t<=t[-1]-loppu)
    if m_.sum()<8: m_=np.ones(len(t),bool)
    return K.arvioi(None,s['vari'],[(s['t'][i],s['f'][i],s['X'][i],s['Y'][i],i,0,0) for i in np.where(m_)[0]],-1e9,kauko=kauko)
def taulu(O,**k):
    R={q:arvioi(s,q[1]=='f',**k) for q,s in O.items()}; o=[]
    for h in sorted({h for h,_ in O}):
        a,b=R.get((h,'n')),R.get((h,'f'))
        if a is None or b is None or 'virhe' in a or 'virhe' in b: continue
        v1,v2=a['vauhti'],b['vauhti']; dt=b['t_keski']-a['t_keski']; iv=np.log(v1/v2)/((v1-v2)/dt) if abs(v1-v2)>.05 else dt/v1; o.append((h,a['omega_deg_s'],b['omega_deg_s'],iv,a['varma'],b['varma'],a['omega_sd_deg_s'],b['omega_sd_deg_s']))
    return pd.DataFrame(o,columns='h n f iv vn vf sn sf'.split())
def tulos(t,nimi):
    t=t[t.vf]; s=np.sign(t.n)==np.sign(t.f); e=np.where(s,abs(K.kierre_myohemmin(t.n.values,t.iv.values)-abs(t.f.values)),60); e=np.minimum(e,60); y=np.where(s,e/abs(t.f),9)>.25; v=t.vn.values.astype(bool)
    d=(K.kierre_myohemmin(t.n.values,t.iv.values)-abs(t.f.values))[s&v]
    print(f'{nimi:26s} n {len(t)} väärä suunta {(~s).sum():2d} yli25 {y.mean():.0%} med {np.median(e):.1f} ka {e.mean():.1f} | lähi varma {v.sum()}: väärä {(~s&v).sum()} yli25 {y[v].mean():.0%} med {np.median(e[v]):.1f} ka {e[v].mean():.1f} harha {np.median(d):+.1f} sd {1.48*np.median(abs(d-np.median(d))):.1f} ilm.sd {np.median(t.sn[v]):.1f}',flush=True)
if __name__=='__main__':
    w=sys.argv[1]
    for peli in sys.argv[2].split(','):
        O=laske(w,peli); print('==',w,peli,len(O))
        for a in (0,.15,.3,.45,.6): tulos(taulu(O,alku=a),f'alusta pois {a} s')
        for l in (.1,.2): tulos(taulu(O,loppu=l),f'lopusta pois {l} s')
