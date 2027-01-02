"""Virhekartta: 1) paljonko kulma muuttuu, kun samasta kuvasta leikataan vierestä (dx, dy); 2) poikkeama heiton tasaisesta radasta kahvan kulman mukaan; 3) onko virhe seuraavassa kuvassa sama."""
import sys; sys.path[:0]=['/home/claude/tyo','/home/claude/tyo/app']; import numpy as np,pickle,arvio4 as A,opeta4 as o4,opeta as op
w=sys.argv[1]; P=dict(np.load(w+'.npz')); KUL=o4.KUL; e180=lambda x:(x+90)%180-90; rng=np.random.default_rng(1); ulos={}; SH=np.arange(-10,11,2)
def kulma(p): 
    z=(p**2*np.exp(2j*np.radians(KUL))[None]).sum(1); return np.degrees(np.angle(z))/2%180
for hal,pelit in(('Turku',['Turku_jwE8','Turku_U']),('Hyvinkää',['06'])):
    F=[]; KK=[]
    for n in pelit:
        D=A.data(w,n); S={(s['h'],s['paa']):s for s in o4.sarjat(n,2.0) if s['kivi']}
        for k,d in D.items():
            r=A.mit(d,k[1]=='f',0)
            if r is None or not r['varma'] or r['jaannos_deg']>6: continue
            g=np.ones(len(d['t']),bool) if k[1]=='f' else d['t']>=d['ti']; s={**d,'t':d['t'][g],'Y':d['Y'][g],'p':d['p'][g]}; th=r['theta0_deg']+o4.rata(s,r['omega_ml_deg_s'],r['t_keski']); a=kulma(s['p']); ok=o4.luot(s['p'])>.5; e=e180(a-th); e=e180(e-np.median(e[ok]))
            F.append(dict(peli=n,h=k[0],paa=k[1],t=s['t'],th=th%180,e=e,ok=ok)); j=np.where(ok)[0]; j=rng.permutation(j)[:4]; i0=np.where(g)[0]
            KK.append(S[k]['K'][i0[j]])
    KK=np.concatenate(KK); KK=KK[rng.permutation(len(KK))[:400]]; a0=kulma(op.ennusta(P,np.ascontiguousarray(KK[:,12:68,12:68]))); H=np.zeros((len(SH),len(SH),3))
    for i,dy in enumerate(SH):
        q=op.ennusta(P,np.ascontiguousarray(np.concatenate([KK[:,12+dy:68+dy,12+dx:68+dx] for dx in SH])))
        for j in range(len(SH)): x=q[j*len(KK):(j+1)*len(KK)]; m=o4.luot(x)>.5; d=abs(e180(kulma(x)-a0)); H[i,j]=np.median(d[m]),np.mean(d[m]>15),1-m.mean()
    ulos[hal]=dict(F=F,H=H,n=len(KK)); x=np.concatenate([f['e'][f['ok']] for f in F]); print(hal,'heittopäitä',len(F),'kuvia',len(x),'poikkeama radasta med %.1f, 90 %% %.1f, yli 15 astetta %.1f %%'%(np.median(abs(x)),np.percentile(abs(x),90),100*np.mean(abs(x)>15)))
    print('siirto 2 px: %.1f, 4 px: %.1f, 6 px %.1f, 10 px: %.1f'%tuple(np.mean([H[5+c,5,0],H[5-c,5,0],H[5,5+c,0],H[5,5-c,0]]) for c in(1,2,3,5)))
    for pa in 'nf':   # perättäisten kuvien virheiden yhteys
        for vi in (1,2,4,8,16,30):
            u=[];v=[]
            for f in F:
                if f['paa']!=pa or len(f['t'])<=vi: continue
                m=f['ok'][vi:]&f['ok'][:-vi]&(abs(f['e'][vi:])<20)&(abs(f['e'][:-vi])<20); u.append(f['e'][:-vi][m]); v.append(f['e'][vi:][m])
            u,v=np.concatenate(u),np.concatenate(v); dt=np.median(np.concatenate([f['t'][vi:]-f['t'][:-vi] for f in F if f['paa']==pa and len(f['t'])>vi])); print(hal,pa,'väli',vi,'%.0f ms'%(1e3*dt),'muutos med %.1f'%np.median(abs(u-v)),'korrelaatio %.2f'%np.corrcoef(u,v)[0,1])
pickle.dump(ulos,open(f'virhekartta_{w}.pkl','wb'))
