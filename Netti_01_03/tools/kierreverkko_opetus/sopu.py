"""Riippumaton mittari: heitto- ja kaukopään kierteen suhde hidastumislakiin. Verkko mittaa päät toisistaan tietämättä; kone = CSV (nykykoodi)."""
import numpy as np,pandas as pd,pickle,sys
from valmis import data
import mittaa as m
CSV=None
def taulu(S,yt,c=.0184):
    global CSV
    if CSV is None: CSV=data()
    d=CSV[CSV.yt==yt]; T={}
    for s in S: T.setdefault((s['peli'],s['h']),{})[s['paa']]=s
    R=[]
    for (p,h),q in T.items():
        if len(q)<2: continue
        a,b=q['n'],q['f']; dt=b['ref']-a['ref']; iv=np.log(a['v']/b['v'])/((a['v']-b['v'])/dt) if abs(a['v']-b['v'])>.05 else dt/a['v']
        r=dict(peli=p,h=h,vari=a['vari'],vn=a['om_itse'],vf=b['om_itse'],yn=a['omega'],yf=b['omega'],med_n=a['med'],med_f=b['med'],inl_f=b['inl'],inl_n=a['inl'],law=c*iv,T_f=b['T'],hyva=a['hyva']&b['hyva'])
        i=(d.hog1_s-a['hog1']).abs()
        if len(i) and i.min()<.8: g=d.loc[i.idxmin()]; r.update(kn=g.omega_deg_s,kf=g.omega_kauko_deg_s,ksd=g.omega_sd_deg_s,kp=g.suunta_p,torm=g.tormays_s-g.hog2_s if g.tormays_s==g.tormays_s else 99.,ristir=g.kierre_lahde=='ristiriita')
        R.append(r)
    return pd.DataFrame(R)
def mitta(a,b,law):
    ok=np.isfinite(a)&np.isfinite(b); s=(np.sign(a)==np.sign(b))&ok; e=np.log(np.abs(a[s]/b[s]))-law[s]; me=np.median(e)
    return dict(n=int(ok.sum()),suunta_eri=int(ok.sum()-s.sum()),harha=round(float(me),3),rob_sd=round(float(1.4826*np.median(abs(e-me))),3),yli_25pc=round(float((abs(e)>.25).sum()+ok.sum()-s.sum())/max(ok.sum(),1),3),keski_abs=round(float(np.minimum(abs(e),1).mean()),3))
def raportti(t,nimi=''):
    ok=t.kn.notna()&t.kf.notna()&(t.torm>1.5); g=t[ok]; print(nimi,'samat heitot, n =',len(g)); print('  nykykoodi       ',mitta(g.kn.values,g.kf.values,g.law.values)); print('  verkko, erikseen',mitta(g.vn.values,g.vf.values,g.law.values)); print('  verkko, yhdessa ',mitta(g.yn.values,g.yf.values,g.law.values))
    x=g[g.hyva]; print('  verkko hyvaksyy %d/%d:'%(len(x),len(g))); print('    nykykoodi     ',mitta(x.kn.values,x.kf.values,x.law.values)); print('    verkko yhdessa',mitta(x.yn.values,x.yf.values,x.law.values))
if __name__=='__main__':
    import pseudo as ps,kulmaverkko as kv
    nimi=sys.argv[1]; yt=dict(m.YT,**{'Turku_5hqF':'5hqF4JGuYEo','09':'pYJJTMWInyA','03':'XNiclCgz8s8','10':'tLmKqOT8TzA','15':'d2zlX2HEMGU'})[nimi]
    for w in sys.argv[2:]:
        P=kv.lataa('kulmaverkko_paino_pieni.npz')['P'] if w=='alku' else dict(np.load(w+'.npz')); S=ps.kasittele(P,[nimi],siirto={(nimi,'n'):(0,15),(nimi,'f'):(0,15)} if nimi in('Turku_N6','Turku_bLgm') else {}); pickle.dump(S,open(f'S_{nimi}_{w}.pkl','wb'),protocol=4)
        for s in S: s['hyva']=ps.hyva(s)
        t=taulu(S,yt); t.to_pickle(f'sopu_{nimi}_{w}.pkl'); raportti(t,f'{nimi} [{w}]'); print('   ',{q:(len(g),sum(s['hyva'] for s in g),round(float(np.median([s['med'] for s in g])),1)) for q in 'nf' for g in [[s for s in S if s['paa']==q]]})
