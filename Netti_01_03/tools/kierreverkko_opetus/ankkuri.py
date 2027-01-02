"""Turku: heittopään merkinnät kaukopään mittauksen ja hidastumislain avulla."""
import numpy as np,pseudo as ps,rata2 as r2,opeta as op,mittaa as m
def lahi_ankkurilla(p,t,ta,om0,sig=.18):
    P=r2.pen(p); om=om0*np.exp(np.linspace(-.6,.6,61)); J=r2.pinta(P,ta,om)+(.5*(np.log(np.abs(om/om0))/sig)**2)[:,None]; a,b=np.unravel_index(J.argmin(),J.shape); return om[a],r2.KUL[b],J.min()
def hae(Pf,Pn,nimet,ven=(1.,),raja_f=(6.5,.7,2.)):
    ps.VENYMA={}; out=[]
    S=ps.kasittele(Pf,nimet); D={}
    for s in S: D.setdefault((s['peli'],s['h']),{})[s['paa']]=s
    for k,q in D.items():
        if len(q)<2: continue
        f,n=q['f'],q['n']
        if not(f['med']<raja_f[0] and f['inl']>raja_f[1] and f['T']>raja_f[2]): continue
        dt=f['ref']-n['ref']; iv=np.log(n['v']/f['v'])/((n['v']-f['v'])/dt) if abs(n['v']-f['v'])>.05 else dt/n['v']; om0=f['omega']*np.exp(ps.C*iv+.03)
        if abs(om0)>300: continue
        out.append((n,f,om0))
    return S,out
if __name__=='__main__':
    P1,P2=dict(np.load('t1.npz')),dict(np.load('g2.npz')); S,o=hae(P1,P2,['Turku_N6','Turku_bLgm']); print('ankkuroituja',len(o),[sum(1 for a in o if a[0]['vari']==v) for v in('keltainen','punainen')])
    for nm,P in (('g2',P2),('t1',P1)):
        pr=[op.ennusta(P,n['K']) for n,f,om in o]
        for v in (1.,1.3,1.7,2.2,3.):
            R={}
            for (n,f,om0),p in zip(o,pr):
                q=ps.oikaise(p,v); vv=r2.nopeus(n['t'],n['Y']); ta=r2.tau(n['t'],vv,ps.C,ref=n['ref']); om,th,J=lahi_ankkurilla(q,n['t'],ta,om0); r=(r2.KUL[q.argmax(1)]-th-om*ta+90)%180-90; R.setdefault(n['vari'][:3],[]).append(np.median(abs(r)))
            print(nm,v,{k:(np.round(np.percentile(x,[25,50,75]),1).tolist(),int((np.array(x)<8).sum()),len(x)) for k,x in R.items()},flush=True)
