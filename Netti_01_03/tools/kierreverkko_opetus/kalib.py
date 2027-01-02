"""Onko mittauksen ilmoittama epävarmuus (omega_sd) oikean kokoinen? Sama laskenta kuin kierreverkko.arvioi, tallennetuista jakaumista."""
import vanha_laki
import sys; sys.path.insert(0,'/home/claude/kivenseuranta/Netti_01_03')
import numpy as np,pickle,pandas as pd,kierreverkko as K,opeta as op,sopu,arvio_yt as ay
def mittaa(p,t,Y):
    if len(t)>90: i=np.unique(np.linspace(0,len(t)-1,90).astype(int)); p=p[i]; ti=t[i]
    else: ti=t
    v=K.vauhti(t,Y); lu=np.sort(p,1)[:,-7:].sum(1); hy=lu>.5; ref=float(np.average(ti,weights=lu**2)); tau=np.interp(ti,t,vanha_laki.kiertoaika(t,v,ref)); T=max(ti[-1]-ti[0],.3); d=max(min(3.,8/T),.8); om=np.arange(-420,420+d,d); P=K._rangaistus(p); k=min(1.,60/len(ti)); J=K._pinta(P,tau,om)*k+K._ennakko(om)[:,None]
    lw=-J; lw-=lw.max(); w=np.exp(lw); w/=w.sum(); po=w.sum(1); s=1 if po[om>0].sum()>=.5 else -1; m=om*s>0; q=po[m]/po[m].sum(); mu=(q*om[m]).sum(); sd=np.sqrt((q*(om[m]-mu)**2).sum()); a,b=np.unravel_index(J.argmin(),J.shape); kul=(K.ku.KUL[b]+om[a]*tau)%180; res=abs(K.ku.ero180(K.ku.KUL[p.argmax(1)],kul)); nh=hy.sum(); med=np.median(res[hy]) if nh>=4 else 99; os_=(res[hy]<12).mean() if nh>=4 else 0; ok=nh>=8 and med<7 and os_>=.65
    return mu,float(np.hypot(sd,2.))*(1 if ok else 2),max(po[om>0].sum(),1-po[om>0].sum()),ok,T,ref,float(np.interp(ref,t,v)),sd
if __name__=='__main__':
    for nimi,w,yt in [(x.split(':')[0],x.split(':')[1],None) for x in sys.argv[1:]]:
        S=pickle.load(open(f'S_{nimi}_{w}.pkl','rb')); P=None; R={}
        for s in S:
            if 'p' not in s:
                P=P or dict(np.load(w+'.npz')); s['p']=op.ennusta(P,s['K'])
            R.setdefault(s['h'],{})[s['paa']]=mittaa(s['p'],s['t'],s['Y'])
        pd.to_pickle(R,f'kalib_{nimi}.pkl'); r=[]
        for h,q in R.items():
            if len(q)<2: continue
            a,b=q['n'],q['f']; dt=b[5]-a[5]; iv=np.log(a[6]/b[6])/((a[6]-b[6])/dt) if abs(a[6]-b[6])>.05 else dt/a[6]; r.append((h,a[0],a[1],a[3],a[4],b[0],b[1],b[3],b[4],iv,a[7],b[7]))
        r=pd.DataFrame(r,columns='h n sn okn Tn f sf okf Tf iv sn0 sf0'.split()); r['law']=.0246*r.iv; r['e']=np.log(abs(r.n/r.f))-r.law; r['s']=np.sqrt((r.sn/r.n)**2+(r.sf/r.f)**2+(.25*r.law)**2); r.to_pickle(f'kalib_{nimi}_r.pkl')
        g=r[(r.n*r.f>0)&r.okn&r.okf]; z=(g.e/g.s); print(nimi,'n',len(r),'suunta eri',int((r.n*r.f<0).sum()),'ok',len(g),'suht. sd lähi %.3f kauko %.3f laki %.3f'%((g.sn/abs(g.n)).median(),(g.sf/abs(g.f)).median(),(.25*g.law).median()),'| virheen hajonta %.3f'%(1.4826*np.median(abs(g.e-g.e.median()))),'bias %.3f'%g.e.median(),'| z: robusti sd %.2f, |z|>2 %.0f %%'%(1.4826*np.median(abs(z-z.median())),100*(abs(z)>2).mean()),flush=True)
