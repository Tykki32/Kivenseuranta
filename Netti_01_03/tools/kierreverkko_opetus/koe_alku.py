"""Muutospiste heittopäässä: mistä alkaen kahva on vapaa. python3 koe_alku.py paino pelit"""
import sys; sys.path.insert(0,'/home/claude/tyo'); import koe_ikkuna as ki,numpy as np,pandas as pd,pickle,os,kierreverkko as K
from koe_ikkuna import vp,LM,EN,C
ETU=1.3
def laske(w,peli):
    f=f'valimA_{w}_{peli}.pkl'
    if os.path.exists(f): return pickle.load(open(f,'rb'))
    S=ki.sarjat(peli); tmp=f'/tmp/paino_{w}.npz'; os.system(f'python3 vie.py {w}.npz {tmp} >/dev/null'); K.PAINOT_MATALA=tmp; K._VERKKO.clear(); net=K.verkko(True); O={}; ku=K.ku; alk=getattr(ku,'_alk',ku.etenemista); ku._alk=alk
    def nor(X): X=(X+.5)*255; return (X-X.mean((1,2,3),keepdims=True))/(X.std((1,2,3),keepdims=True)+8.)*.25
    ku.etenemista=(lambda m_,x:alk(m_,nor(x).astype(np.float32))) if w.endswith('n') else alk
    for k,s in S.items():
        ti=s['t_irr']; ix=[i for i in range(len(s['t'])) if (k[1]=='f' and s['ulk'][i]<.6) or (k[1]=='n' and s['t'][i]>=ti-ETU)]
        if len(ix)<8: continue
        if k[1]=='f' and len(ix)>90: ix=[ix[j] for j in np.unique(np.linspace(0,len(ix)-1,90).astype(int))]
        vp.NYT['s']=s; hav=[(s['t'][i],s['f'][i],s['X'][i],s['Y'][i],i,0,0) for i in ix]; r=LM(None,s['vari'],s['t'][ix],s['X'][ix],s['Y'][ix],hav)
        if r is None: continue
        O[k]=dict(t=s['t'][ix],f=s['f'][ix],X=s['X'][ix],Y=np.asarray(r[1]),p=EN([net],np.array(r[0],np.uint8),kierrot=(0,)),t_irr=ti,vari=s['vari'])
    pickle.dump(O,open(f,'wb')); return O
OM=np.arange(-300.,301.,6.)
def alku(s,kappa,mini=.7,etu=ETU,taka=.6):
    t=s['t']; v=K.vauhti(t,s['Y']); P=K._rangaistus(s['p']); ref=t[-1]-.4; R=K.kierreradat(t,v,ref,OM); E=K._ennakko(OM); b=None
    for c in np.arange(max(t[0],s['t_irr']-etu),min(s['t_irr']+taka,t[-1]-mini)+1e-6,.1):
        m=t>=c-1e-6
        if m.sum()<8: break
        J=(K._pinta(P[m],R[:,m])+E[:,None]).min()+kappa*(~m).sum()
        if b is None or J<b[0]: b=(J,c)
    return b[1] if b else s['t_irr']
def taulu(O,valinta,R=None):
    A={}
    for q,s in O.items():
        if q[1]=='f': A[q]=R[q] if R else ki.arvioi(s,True); continue
        C['s']=s; c=valinta(s); m=s['t']>=c-1e-6
        if m.sum()<8: m[-8:]=True
        A[q]=K.arvioi(None,s['vari'],[(s['t'][i],s['f'][i],s['X'][i],s['Y'][i],i,0,0) for i in np.where(m)[0]],-1e9,kauko=False)
    o=[]
    for h in sorted({h for h,_ in O}):
        a,b=A.get((h,'n')),A.get((h,'f'))
        if a is None or b is None or 'virhe' in a or 'virhe' in b: continue
        v1,v2=a['vauhti'],b['vauhti']; dt=b['t_keski']-a['t_keski']; iv=np.log(v1/v2)/((v1-v2)/dt) if abs(v1-v2)>.05 else dt/v1; o.append((h,a['omega_deg_s'],b['omega_deg_s'],iv,a['varma'],b['varma'],a['omega_sd_deg_s'],b['omega_sd_deg_s'],a['ikkuna_s']))
    return pd.DataFrame(o,columns='h n f iv vn vf sn sf T'.split()),A
if __name__=='__main__':
    w=sys.argv[1]
    for peli in sys.argv[2].split(','):
        O=laske(w,peli); print('==',w,peli,len(O),flush=True); R=None
        for nimi,f in (('irrotuksesta',lambda s:s['t_irr']),('viimeiset 0,8 s',lambda s:s['t'][-1]-.8),('viimeiset 1,0 s',lambda s:s['t'][-1]-1.)):
            t,A=taulu(O,f,R); R={q:x for q,x in A.items() if q[1]=='f'}; ki.tulos(t,nimi)
