"""Onko kahva vapaa jo ennen ohjelman irrotushetkeä? Rata mitataan irrotuksen jälkeen, jatketaan taaksepäin ja verrataan kuvittain (y1: ei "en näe" -opetusta, z4: lopullinen)."""
import sys; sys.path[:0]=['/home/claude/tyo','/home/claude/tyo/app']; import mittaa as m,pseudo as ps,numpy as np,opeta as op,pickle,koe_ikkuna as ki,kierreverkko as K
from koe_ikkuna import C
KUL=K.ku.KUL; P={w:dict(np.load(w+'.npz')) for w in('y1','z4')}; B=np.arange(-2.6,.41,.2)
for v in sys.argv[1].split(','):
    d=m.lataa(v); S=[]
    for h,n,f in m.jarjesta(d):
        if n is None or n.get('t_irr') is None: continue
        o=np.where(n['ulk']<.3)[0]
        if len(o)<20: continue
        KK,Y=ps.keskita(n); S.append(dict(h=h['tunnus'],K=KK[o],t=np.asarray(n['t'])[o],Y=np.asarray(Y)[o],ti=n['t_irr'],vari=n['vari']))
    q={w:op.ennusta(P[w],np.concatenate([s['K'] for s in S])) for w in P}; a=0; R=[]; D=[]
    for s in S:
        j=slice(a,a+len(s['t'])); a+=len(s['t']); p1,p4=q['y1'][j],q['z4'][j]; g=s['t']>=s['ti']
        if g.sum()<10: continue
        C['s']=dict(p=p4[g]); r=K.arvioi(None,s['vari'],[(t,i,0.,y,i,0,0) for i,(t,y) in enumerate(zip(s['t'][g],s['Y'][g]))],-1e9)
        if 'virhe' in r or not r['varma'] or abs(r['omega_deg_s'])<25: continue
        th=r['theta0_deg']+K.kierreradat(s['t'],np.maximum(K.vauhti(s['t'],s['Y']),1.),r['t_keski'],np.array([r['omega_ml_deg_s']]))[0]
        e=lambda p:abs((KUL[p.argmax(1)]-th+90)%180-90)<14; l4=np.sort(p4,1)[:,-7:].sum(1)>.5; ok=e(p1); R+=list(zip(s['t']-s['ti'],ok,l4,l4&e(p4)))
        # vapaan kahvan alku: kuinka kauas taaksepäin yli 70 % kuvista osuu radalle (0,3 s ikkuna)
        x=s['t']-s['ti']; al=0.
        for c in np.arange(-.15,-3,-.1):
            w=(x>=c-.15)&(x<c+.15)
            if w.sum()<4 or ok[w].mean()<.65: break
            al=c-.15
        D.append((al,np.interp(s['ti']+al,s['t'],s['Y']),np.interp(s['ti'],s['t'],s['Y'])))
    R=np.array(R,float); D=np.array(D); print('==',v,'heittoja',len(D))
    print(' ennen irr s  '+' '.join('%5.1f'%b for b in B[:-1])); 
    for i,nm in((1,'radalla y1'),(2,'z4 näkee  '),(3,'z4 radalla')): print(' ',nm,' '.join('%5.0f'%(100*R[(R[:,0]>=a_)&(R[:,0]<b_),i].mean()) if ((R[:,0]>=a_)&(R[:,0]<b_)).sum()>10 else '    -' for a_,b_ in zip(B[:-1],B[1:])))
    print('  vapaa jo ennen ohjelman irrotusta: yli 0,3 s %.0f %%, yli 0,6 s %.0f %%, yli 1 s %.0f %%; vapaan alku Y med %.0f (10 %% %.0f)'%(100*np.mean(D[:,0]<-.3),100*np.mean(D[:,0]<-.6),100*np.mean(D[:,0]<-1),np.median(D[:,1]),np.percentile(D[:,1],10)),flush=True)
