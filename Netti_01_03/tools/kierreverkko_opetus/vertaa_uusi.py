"""Uuden pelin (THeEAsTpjXo) tulokset: nykyinen koodi ja verkko samoista ruuduista, päät toisistaan riippumatta. Ajat: puoliskojen aikaero."""
import sys; sys.path.insert(0,'/home/claude/kivenseuranta/Netti_01_03'); sys.path.insert(0,'/home/claude/tyo/app')
import pickle,numpy as np,pandas as pd,kierreverkko as K
def lataa():
    a,b=[pickle.load(open(f'/home/claude/tyo/keruu/Turku_THeE{x}.pkl','rb')) for x in('','_b')]; O=[]
    for d,ehto,of in((a,lambda h:h['f_alku']<5000*30-600,0),(b,lambda h:h['f_alku']>=5000*30-600,100000)):
        H={k:h for k,h in d['heitot'].items() if ehto(h)}
        for k,h in H.items(): O.append((k+of,h,None,None))
        for s in d['leikkeet']:
            # sarja kuuluu heittoon ajan ja päädyn mukaan
            t0=s['f'][0]; c=[k for k,h in H.items() if h['vari']==s['vari'] and ((not s['kauko'] and h['puoli']==s['puoli'] and -60<=t0-h['f_alku']<=900) or (s['kauko'] and h['puoli']!=s['puoli'] and h['hog1_f'] and 0<=t0-h['hog1_f']<=1300))]
            if c: k=min(c,key=lambda k:abs(t0-(H[k]['hog1_f'] or H[k]['f_alku']))) ; O.append((k+of,None,'f' if s['kauko'] else 'n',s))
    return O
if __name__=='__main__':
    O=lataa(); H={k:h for k,h,_,s in O if h}; S={}
    for k,_,q,s in O:
        if s is not None and ((k,q) not in S or len(s['t'])>len(S[k,q]['t'])): S[k,q]=s
    print('heittoja',len(H),'lähi',sum(q=='n' for _,q in S),'kauko',sum(q=='f' for _,q in S),'kestot koodi/verkko s',[round(float(np.median([s[m]['kesto_s'] for s in S.values()])),2) for m in('koodi','verkko')])
    R=[]
    for k,h in H.items():
        if (k,'n') not in S or (k,'f') not in S: continue
        a,b=S[k,'n'],S[k,'f']; r=dict(h=k,puoli=h['puoli'],vari=h['vari'],hog1=h['hog1_f']/30 if h['hog1_f'] else np.nan,hh=(h['hog2_f']-h['hog1_f'])/30 if h['hog2_f'] and h['hog1_f'] else np.nan,torm=(h['kauko'] or {}).get('f_tormays'))
        va,vb=K.vauhti(a['t'],a['Y']),K.vauhti(b['t'],b['Y'])
        for m in('koodi','verkko'):
            x,y=a[m],b[m]
            if 'virhe' in x or 'virhe' in y or x.get('omega_deg_s') is None or y.get('omega_deg_s') is None: continue
            tx=x.get('t_keski') or a['t'].mean(); ty=y.get('t_keski') or b['t'].mean(); v1,v2=float(np.interp(tx,a['t'],va)),float(np.interp(ty,b['t'],vb)); dt=ty-tx; iv=np.log(v1/v2)/((v1-v2)/dt) if abs(v1-v2)>.05 else dt/v1
            r.update({m+'_n':x['omega_deg_s'],m+'_f':y['omega_deg_s'],m+'_iv':iv,m+'_ok':bool(x.get('varma')) and bool(y.get('varma')),m+'_sn':x['omega_sd_deg_s'],m+'_sf':y['omega_sd_deg_s'],m+'_odotus':float(np.sign(x['omega_deg_s'])*K.kierre_myohemmin(x['omega_deg_s'],iv))})
        R.append(r)
    R=pd.DataFrame(R); R.to_pickle('/home/claude/tyo/uusi_tulos.pkl'); print('heittoja molemmissa päissä',len(R)); print(R[['h','puoli','vari','hog1','hh','koodi_n','koodi_f','verkko_n','verkko_f','verkko_odotus','verkko_ok']].round(1).to_string())
