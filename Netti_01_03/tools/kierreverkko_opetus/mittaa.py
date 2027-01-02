"""Heittokohtaiset omegat verkolla molemmista päistä erikseen (ei tietoa päiden välillä) + vertailu CSV:n nykykoodiin."""
import pickle,numpy as np,pandas as pd,rata2 as r2,kulmaverkko as kv,opeta as op,os,sys
C=.022
def lataa(nimi):
    """keruu/<nimi>.pkl tai palvelimella leikattu tuodut/<id>.npz (nimi = Turku_<id>)"""
    import os,json
    p=f'keruu/{nimi}.pkl'; q=f"tuodut/{nimi.replace('Turku_','',1)}.npz"
    if not os.path.exists(p) and os.path.exists(q):
        d=np.load(q,allow_pickle=False); m=json.loads(bytes(d['meta']).decode()); L=[]
        for k,s in enumerate(m['sarjat']): A=d[f'A{k}']; L.append(dict(s,t=A[:,0],f=A[:,1].astype(int),X=A[:,2],Y=A[:,3],ulk=A[:,4],kuvat=d[f'K{k}']))
        return dict(video=m['tunnus'],kansio='palvelin',fps=m['fps'],leikkeet=L,heitot={h['tunnus']:h for h in m['heitot']},valmis=True)
    return pickle.load(open(p,'rb'))
def jarjesta(d):
    """yhdista lähi- ja kaukosarjat heittoihin: lähisarja h, kaukosarja saman värin hog2-ajalla"""
    H=list(d['heitot'].values()); fps=d['fps']; out=[]
    N=[s for s in d['leikkeet'] if not s['kauko']]; F=[s for s in d['leikkeet'] if s['kauko']]
    for h in H:
        n=[s for s in N if s['puoli']==h['puoli'] and s['vari']==h['vari'] and h['hog1_f'] and abs(s['f'][-1]-h['hog1_f'])<150]
        f=[s for s in F if s['puoli']!=h['puoli'] and s['vari']==h['vari'] and h['hog2_f'] and -90<s['f'][0]-h['hog2_f']<400]
        out.append((h,n[0] if n else None,f[0] if f else None))
    return out
def ruudut(s,kauko):
    o=s['ulk']<.3
    if not kauko: o&=(s['t']>=s['t_irr'])
    return o
def sarja(P,s,kauko,c=C,alku=0.):
    o=ruudut(s,kauko)
    if not kauko and alku: o&=s['t']>=s['t_irr']+alku
    if o.sum()<8: return None
    t,Y=s['t'][o],s['Y'][o]; j=np.argsort(t); t,Y=t[j],Y[j]; p=op.ennusta(P,s['kuvat'][o][j]) if not isinstance(P,str) else s[P][o][j]
    v=r2.nopeus(t,Y); q=np.sort(p,1)[:,-7:].sum(1); w=q>.5
    if w.sum()<6: return None
    ref=np.average(t,weights=q**2); r=r2.sovita(p,t,r2.tau(t,v,c,ref=ref)); r.update(ref=ref,n=len(t),T=t[-1]-t[0],v=np.interp(ref,t,v),v0=v[0],v1=v[-1],res_med=np.median(abs(r['res'][w])),osuus=w.mean()); return r
def taulu(nimi,P,yt=None,c=C):
    d=lataa(nimi); R=[]
    csv=None
    if yt: from valmis import data; csv=data(); csv=csv[csv.yt==yt]
    for h,n,f in jarjesta(d):
        r=dict(peli=nimi,h=h['tunnus'],vari=h['vari'],hog1=h['hog1_f']/d['fps'] if h['hog1_f'] else np.nan,v1=h['v']['nopeus_hog1'],hog2=h['hog2_f']/d['fps'] if h['hog2_f'] else np.nan)
        for nm,s,k in (('n',n,False),('f',f,True)):
            q=sarja(P,s,k,c) if s is not None else None
            if q: r.update({nm+'_'+a:q[a] for a in ('omega','sd','p','ref','n','T','v','v0','v1','res_med','osuus','kesk')})
        if csv is not None and r['hog1']==r['hog1']:
            i=(csv.hog1_s-r['hog1']).abs(); 
            if i.min()<.8: g=csv.loc[i.idxmin()]; r.update(k_n=g.omega_deg_s,k_nsd=g.omega_sd_deg_s,k_f=g.omega_kauko_deg_s,k_p=g.suunta_p,tormays=g.tormays_s,csv_hog2=g.hog2_s)
        R.append(r)
    return pd.DataFrame(R)
YT={'Matarmaa':'OV0TNEbqr5o','Saarelainen':'YtqtboVHyxY','Video1':'hnTTLqHr5x8','Hakkinen':'_ts42UOgosk','Ahrenberg':'MBbU2gcbQNg','Turku_N6':'N6_-KcwwhIg','Turku_5hqF':'5hqF4JGuYEo','Turku_bLgm':None}
def vertaa(t,c=C,nayta=True):
    """Riippumaton mittari: lähi- ja kaukopään suhteen hajonta lain ympärillä (robusti)."""
    t=t.copy(); g=t[(t.n_p>.98)&(t.f_p>.98)] if 'f_p' in t else t
    dt=(t.f_ref-t.n_ref); t['iv']=np.where(abs(t.n_v-t.f_v)>.05,np.log(t.n_v/t.f_v)/((t.n_v-t.f_v)/dt),dt/t.n_v)
    o={}
    for nm,a,b in (('verkko',t.n_omega,t.f_omega),('kone',t.k_n,t.k_f)):
        ok=np.isfinite(a)&np.isfinite(b)&np.isfinite(t.n_omega)&np.isfinite(t.f_omega)&np.isfinite(t.k_n)&np.isfinite(t.k_f)
        sama=(np.sign(a)==np.sign(b))[ok]; x=(np.log(abs(a)/abs(b)))[ok&(np.sign(a)==np.sign(b))]; e=x-c*t.iv[x.index]; m=np.median(e); o[nm]=dict(n=int(ok.sum()),sama_suunta='%d/%d'%(sama.sum(),len(sama)),vakio=round(m,3),rob_sd=round(1.4826*np.median(abs(e-m)),3),yli_30pc=round(float((abs(e-m)>.3).mean()),3))
    return o
if __name__=='__main__':
    P=kv.lataa('kulmaverkko_paino_pieni.npz')['P']
    for n in sys.argv[1:]:
        t=taulu(n,P,YT.get(n)); t.to_pickle(f'keruu/taulu_{n}.pkl'); pd.set_option('display.width',250); print(t[[x for x in ['h','vari','n_omega','n_sd','n_p','n_res_med','n_n','k_n','k_nsd','f_omega','f_sd','f_p','f_res_med','f_n','f_T','f_v0','f_v1','k_f'] if x in t]].round(1).to_string()); print(n,vertaa(t))
