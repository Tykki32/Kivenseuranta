import sys; sys.path.insert(0,'/home/claude/kivenseuranta/Netti_01_03')
import numpy as np,pandas as pd,pickle,os,kierreverkko as K
P=['01','02','04','05','06','07','08','11','12','Ahrenberg','03','09','03_b','09_b']; w=sys.argv[1] if len(sys.argv)>1 else 'gF'
def parit(P,w):
    T=[]
    for n in P:
        f=f'mitta2_{n}_{w}.pkl'
        if not os.path.exists(f): print('ei',n); continue
        R=pickle.load(open(f,'rb')); s=pd.read_pickle(f'sopu_{n}_gF.pkl') if os.path.exists(f'sopu_{n}_gF.pkl') else None; s=s.set_index('h') if s is not None else None
        for (h,q),a in R.items():
            if q!='n' or (h,'f') not in R: continue
            b=R[h,'f']; dt=b['ref']-a['ref']; iv=np.log(a['v']/b['v'])/((a['v']-b['v'])/dt) if abs(a['v']-b['v'])>.05 else dt/a['v']; r=dict(osa=n,p=n.split('_')[0],h=h,vari=a['vari'],n=a['om'],f=b['om'],sn=a['sd'],sf=b['sd'],ok=a['ok']&b['ok'],hyl=a['hyl']|b['hyl'],psn=a['ps'],psf=b['ps'],iv=iv,dt=dt,v1=a['v'],v2=b['v'],Tf=b['T'],Tn=a['T'],medn=a['med'],medf=b['med'])
            if s is not None and h in s.index: r.update({k:s.loc[h,k] for k in('kn','kf','torm','vn','vf') if k in s})
            T.append(r)
    return pd.DataFrame(T)
def ylos(f,iv,uusi=True): r=K.HIDASTUMINEN_A/K.HIDASTUMINEN_B; return (abs(f)+r)*np.exp(K.HIDASTUMINEN_B*iv)-r if uusi else abs(f)*np.exp(.0246*iv)
def mitta(n,f,iv,uusi):
    s=np.sign(n)==np.sign(f); e=np.log(abs(n)/ylos(f,iv,uusi)); d=np.where(s,abs(n)-ylos(f,iv,uusi),abs(n)+abs(f)); return dict(n=len(n),yli25=round(100*float(((abs(e)>.25)|~s).mean()),1),suunta=int((~s).sum()),hajonta=round(float(1.4826*np.median(abs(e[s]-np.median(e[s])))),3),harha=round(float(np.median(e[s])),3),d_med=round(float(np.median(abs(d))),1),d_p90=round(float(np.percentile(abs(d),90)),1))
if __name__=='__main__':
    t=parit(P,w); g=t[t.kn.notna()&t.kf.notna()&(t.torm>1.5)]; print('heittoja',len(g))
    M=lambda x,a,b,u:mitta(x[a].values,x[b].values,x.iv.values,u)
    print('koodi, vanha laki  ',M(g,'kn','kf',False)); print('koodi, uusi laki   ',M(g,'kn','kf',True)); print('verkko, vanha laki ',M(g,'vn','vf',False)); print('verkko, uusi laki  ',M(g,'n','f',True)); x=g[~g.hyl]; print('  - väärät kohteet  ',M(x,'n','f',True)); x=x[x.ok]; print('  - vain varmat     ',M(x,'n','f',True)); print('    samat, koodi    ',M(x,'kn','kf',True)); print('    samat, vanha laki',M(x,'n','f',False))
    for p,q in g.groupby('p'): print('%-10s n %3d  koodi %4.0f %%  aamu %4.0f %%  nyt %4.0f %%  suunta %d/%d/%d'%(p,len(q),M(q,'kn','kf',True)['yli25'],M(q,'vn','vf',False)['yli25'],M(q,'n','f',True)['yli25'],M(q,'kn','kf',True)['suunta'],M(q,'vn','vf',False)['suunta'],M(q,'n','f',True)['suunta']))
    # epävarmuuden kalibrointi: yhdista_laki:n chi2
    y=g[~g.hyl&g.ok&(g.n*g.f>0)]; r=K.HIDASTUMINEN_A/K.HIDASTUMINEN_B
    for ss in (.15,.2,.25,.3):
        E=np.exp(K.HIDASTUMINEN_B*y.iv); pr=(abs(y.f)+r)*E-r; dk=(abs(y.f)+r)*E*K.HIDASTUMINEN_B*y.iv*ss; z=(abs(y.n)-pr)/np.sqrt(y.sn**2+(E*y.sf)**2+dk**2); print('sigma_suht %.2f: z robusti %.2f sd %.2f |z|>3 %.1f %%'%(ss,1.4826*np.median(abs(z-np.median(z))),z.std(),100*(abs(z)>3).mean()))
    t.to_pickle(f'parit2_{w}.pkl')
