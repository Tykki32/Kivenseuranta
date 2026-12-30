"""Uudella lailla sama laskenta kuin kierreverkko.arvioi, päät toisistaan riippumatta. Tulos mitta2_<osa>.pkl: {(h,paa): dict}"""
import sys; sys.path.insert(0,'/home/claude/kivenseuranta/Netti_01_03')
import numpy as np,pickle,pandas as pd,os,kierreverkko as K,opeta as op
def post(p,t,i,Y,A=None,B=None):
    v=K.vauhti(t,Y); ti=t[i]; lu=np.sort(p,1)[:,-7:].sum(1); hy=lu>.5; ref=float(np.average(ti,weights=lu**2)); T=max(ti[-1]-ti[0],.3); d=max(min(3.,8/T),.8); om=np.arange(-420,420+d,d); P=K._rangaistus(p); k=min(1.,60/len(ti))
    rata=lambda o:np.stack([np.interp(ti,t,x) for x in K.kierreradat(t,v,ref,o,A,B)]); J=K._pinta(P,rata(om))*k+K._ennakko(om)[:,None]; lw=-J; lw-=lw.max(); w=np.exp(lw); w/=w.sum(); po=w.sum(1); s=1 if po[om>0].sum()>=.5 else -1; m=om*s>0; q=po[m]/po[m].sum(); mu=(q*om[m]).sum(); sd=np.sqrt((q*(om[m]-mu)**2).sum())
    a,b=np.unravel_index(J.argmin(),J.shape); kul=(K.ku.KUL[b]+rata(om[a:a+1])[0])%180; res=abs(K.ku.ero180(K.ku.KUL[p.argmax(1)],kul)); nh=int(hy.sum()); med=np.median(res[hy]) if nh>=4 else 99.; os_=(res[hy]<12).mean() if nh>=4 else 0.; ok=nh>=8 and med<7 and os_>=.65; ps_=max(po[om>0].sum(),1-po[om>0].sum())
    return dict(om=float(mu),sd=float(np.hypot(sd,2.))*(1 if ok else 2),ok=bool(ok),ps=float(ps_),T=float(T),ref=ref,v=float(np.interp(ref,t,v)),med=float(med),inl=float(os_),nh=nh)
if __name__=='__main__':
    w=sys.argv[1]; P=dict(np.load(w+'.npz'))
    for n in sys.argv[2].split(','):
        if os.path.exists(f'mitta2_{n}_{w}.pkl'): continue
        f=next(x for x in (f'S_{n}_gF.pkl',f'S_{n}_g3.pkl',f'S_{n}_tL.pkl') if os.path.exists(x)); R={}; PP={}
        for s in pickle.load(open(f,'rb')):
            t=s['t']; i=np.arange(len(t)) if len(t)<=90 else np.unique(np.linspace(0,len(t)-1,90).astype(int)); p=op.ennusta(P,s['K'][i]); r=post(p,t,i,s['Y']); r.update(vari=s['vari'],hog1=s['hog1'],hyl=(not n.startswith('Turku_N6') and s['vari']=='punainen' and K.punaista(s['K'][i][:,12:68,12:68])<K.MIN_PUNAISTA)); R[s['h'],s['paa']]=r; PP[s['h'],s['paa']]=(p.astype(np.float16),t,i,s['Y'])
        pickle.dump(R,open(f'mitta2_{n}_{w}.pkl','wb')); pickle.dump(PP,open(f'p2_{n}_{w}.pkl','wb')); print(n,len(R),flush=True)
