"""Hidastumislaki kaukopään ikkunoista verkon jakaumilla: J(c,q) sarjoittain; dw/dt=-c*w*(|w|/60)^(p-1)/v^q. Vauhtiraja 0,15 m/s."""
import sys,numpy as np,pickle,pseudo as ps,rata2 as r2
Cg=np.r_[0,.005,.01,.014,.0184,.023,.028,.034,.041,.05,.065,.085]; Q=[0.,.5,1.,1.5]
def laske(w,nimet,siirto={}):
    P=dict(np.load(w+'.npz')); S=ps.kasittele(P,nimet,siirto=siirto); out=[]
    for s in S:
        if s['paa']!='f' or not ps.hyva(s) or s['n']<50: continue
        v=r2.nopeus(s['t'],s['Y']); o=v>.15; o[:np.argmax(o)]=False
        t,vv,p=s['t'][o],v[o],s['p'][o]
        if len(t)<40 or t[-1]-t[0]<3: continue
        i=np.unique(np.linspace(0,len(t)-1,110).astype(int)); T=t[-1]-t[0]; pe=r2.pen(p)[i]; om=s['omega']+np.arange(-12,12.01,.4); J=np.empty((len(Q),len(Cg)))
        for a,q in enumerate(Q):
            for b,c in enumerate(Cg): J[a,b]=r2.pinta(pe,r2.tau(t,vv,c,q)[i],om).min()
        out.append(dict(peli=s['peli'],h=s['h'],om=abs(s['omega']),T=T,v=float(np.median(vv)),J=J))
    return out
if __name__=='__main__':
    o=laske(sys.argv[1],sys.argv[2].split(',')); pickle.dump(o,open(sys.argv[3],'wb')); print(len(o))
