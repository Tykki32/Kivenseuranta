"""Nopeiden kierteiden testi: oikean sarjan jakaumia kierretään niin, että kierre on haluttu; + muuttuuko mikään tavallisista mittauksista."""
import sys; sys.path[:0]=['/home/claude/tyo','/home/claude/tyo/app']; import numpy as np,arvio4 as A,kierreverkko as K,copy
def kierra(s,w,v,ref,uusi):
    t=s['t']; a=K.kierreradat(t,v,ref,np.array([w]))[0]; b=K.kierreradat(t,v,ref,np.array([uusi]))[0]; m=np.arange(31); F=np.fft.rfft(s['p'],axis=1)*np.exp(-2j*np.pi*m*((b-a)/180.)[:,None]); return np.clip(np.fft.irfft(F,60,axis=1),1e-7,None).astype(np.float32)
for n in sys.argv[2].split(','):
    D=A.data(sys.argv[1],n); muut=[]; T={u:[] for u in(300,450,600,720,900)}; nn=0
    for (h,p),s in D.items():
        K.HAKURAJA_NOPEA=420.; a=A.mit(s,p=='f',0); K.HAKURAJA_NOPEA=1080.; b=A.mit(s,p=='f',0)
        if a is None: continue
        nn+=1
        if a['omega_deg_s']!=b['omega_deg_s']: muut.append((h,p,round(a['omega_deg_s']),bool(a['varma']),round(b['omega_deg_s']),bool(b['varma'])))
        if not a['varma']: continue
        g=np.ones(len(s['t']),bool) if p=='f' else s['t']>=s['ti']; s={**s,**{k:s[k][g] for k in('t','Y','p')}}; v=K.vauhti(s['t'],s['Y'])
        for u in T:
            q=dict(s,p=kierra(s,a['omega_ml_deg_s'],v,a['t_keski'],np.sign(a['omega_deg_s'])*u)); r=A.mit(q,p=='f',9.) if p=='n' else A.mit(q,True,0); T[u].append((p,r['omega_deg_s']*np.sign(a['omega_deg_s'])/u,bool(r['varma'])))
    print(n,'mittauksia',nn,'muuttui',len(muut),muut[:8])
    for u in T:
        for p in 'nf': x=np.array([(b,c) for a_,b,c in T[u] if a_==p]); print(f'   {u} °/s {p}: n {len(x)}, 5 % sisällä {np.mean(abs(x[:,0]-1)<.05):.0%}, varmoja {x[:,1].mean():.0%}, varma mutta väärin {int(((abs(x[:,0]-1)>.1)&(x[:,1]>0)).sum())}',flush=True)
