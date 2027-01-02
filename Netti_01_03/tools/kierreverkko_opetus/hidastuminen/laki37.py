"""Uuden lain tarkistus ohjelman omalla koodilla: 1) lukituksen osuus ja todennäköisyyden kalibrointi 2056 heitossa, 2) koko radan loppuosa kuvien kulmia vastaan."""
import sys,pickle; sys.path[:0]=['/home/claude/kivenseuranta/Netti_01_03','/home/claude/tyo']; import numpy as np,pandas as pd,kierreverkko as K,laki20 as L; from scipy.optimize import minimize
R=pd.read_pickle('/home/claude/tyo/laki20_heitot.pkl'); hj=K.LUKITUS_HAJONTA
def aja(kulmat,om=None):
    o=[]
    for r in R.itertuples():
        n=(r.tn,np.radians(r.on),np.radians(r.sn),True); f=(r.tf,np.radians(r.of),np.radians(r.sf),True); o.append(K.yhdista_laki(n,f,r.tan,r.taf,r.v1,r.v2,kulmat=(0.,(180+r.phi_k)%360) if kulmat else None))
    return o
# kulmat tunnetaan ankkureissa; siirretään mittaushetkiin lain mukaan, jotta ohjelman oma laskenta pätee
def vali(r,t0,t1,om,tr):
    w=r.nt if t1<=r.nt[0][-1]+1 and t0>=r.nt[0][0]-1 and tr==r.tn else r.ft; t=np.linspace(min(t0,t1),max(t0,t1),40); 
    if t[-1]-t[0]<1e-3: return 0.
    v=np.maximum(np.interp(t,*w),.1); x=K.kierreradat(t,v,float(np.clip(tr,t[0],t[-1])),np.array([om]))[0]; return float(np.interp(t1,t,x)-np.interp(t0,t,x))
R['phi_k']=[r.phi+vali(r,r.tn,r.tan,r.on,r.tn)+vali(r,r.taf,r.tf,r.of,r.tf) for r in R.itertuples()]
U=aja(True); luk=np.array([u['lahde']=='kulmista' for u in U]); p=np.array([u['p_lukitus'] or np.nan for u in U]); print('ristiriita',sum(u['ristiriita'] for u in U),'| lukittu %d / %d, p keskimäärin %.4f'%(luk.sum(),len(U),np.nanmean(p)))
# ero / laskettu epävarmuus
Z=aja(False); m=np.array([not z['ristiriita'] for z in Z]); e=np.array([L.w360(r.phi-z['N']*360) for r,z in zip(R.itertuples(),Z)])[m]; sd=np.maximum(np.array([z['N_sigma']*360 for z in Z])[m],5)
def nll(x,pr=False):
    w=1/(1+np.exp(-x[0])); k1,k2=np.exp(x[1:3]); y=1/(1+np.exp(-x[3])); g=lambda e,k:np.exp(-.5*(e/k/sd)**2)/(k*sd*2.5066); f=sum((1-y)*(w*g(e+360*j,k1)+(1-w)*g(e+360*j,k2)) for j in(-1,0,1))+y/360; return (w,k1,k2,y) if pr else -np.log(f).sum()
r=minimize(nll,[1.,0.,.7,-4.5],method='Nelder-Mead',options=dict(maxiter=2000)); print('sovitettu hajonta: osuus %.2f kerroin %.2f ja %.2f, yllätyksiä %.3f'%nll(r.x,True),'-ll %.1f'%r.fun,'| ohjelman nykyiset -ll %.1f'%nll([np.log(.73/.27),0.,np.log(2.),np.log(.011/.989)])); print('|ero|/sd prosenttipisteet',np.percentile(abs(e)/sd,[50,80,90,95,99]).round(2),'yli 90°: %.1f %%'%(100*(abs(e)>90).mean()),'yli 135°: %.1f %%'%(100*(abs(e)>135).mean()))
# loppuosa: kaukopään mittauksesta viimeiseen lukemaan ohjelman koko_rata-kaavalla
D=pd.read_pickle('/home/claude/tyo/laki36.pkl').set_index(['peli','h']); Q=R.drop_duplicates(['peli','h']).set_index(['peli','h']); w=[]
for k,d in D.iterrows():
    q=Q.loc[k]; t,v=q.ft; i=int(np.argmin(abs(t-q.tf))); 
    c=np.polyfit(t[(t>=q.tf)&(v>.12)],v[(t>=q.tf)&(v>.12)]**1.25,1) if ((t>=q.tf)&(v>.12)).sum()>5 else (np.nan,0); tp=-c[1]/c[0]; r_=dict(N=0.,N_sigma=0.,omega1=np.radians(q.of),omega2=np.radians(q.of),kerroin=1.,v1=1.,v2=float(np.interp(q.tf,t,v)),omega1_sd=2.,omega2_sd=q.sf); N,s=K.koko_rata(r_,0.,0.,q.tf,tp); w.append((N*360,s*360,tp-q.tf-d['T']))
D[['lop','ls','jalj']]=w; e=D.lop-D.tot; print('koko_rata, loppuosa pysähtymiseen asti - viimeiseen lukemaan asti luettu: mediaani %+.1f°, hajonta %.1f° (laskettu epävarmuus %.1f°); lukemien jälkeen pysähtymiseen %.1f s'%(e.median(),1.48*abs(e-e.median()).median(),D.ls.median(),D.jalj.median()),'| eksponentiaalinen viimeiseen lukemaan asti %+.1f°'%(D.eks-D.tot).median())
print('\n--- loppuosan erittely'); mad=lambda x:1.48*abs(x-x.median()).median()
E_=[]
for k,d in D.iterrows():
    q=Q.loc[k]; t,v=q.ft; T1=q.tf+d['T']; tp=T1+d.jalj; kx=max(np.log(q.on/q.of)/(q.tf-q.tn),0); eks=q.of*(1-np.exp(-kx*(tp-q.tf)))/max(kx,1e-6); v2=float(np.interp(q.tf,t,v)); tt=np.linspace(q.tf,T1,200); vi=np.maximum(v2*np.maximum(1-(tt-q.tf)/(tp-q.tf),0)**.8,.02); x=K.kierreradat(tt,vi,q.tf,np.array([q.of]))[0][-1]; va=np.maximum(np.interp(tt,t,v),.1); y=K.kierreradat(tt,va,q.tf,np.array([q.of]))[0][-1]; E_.append((eks-d.tot,x-d.tot,y-d.tot,v2,np.interp(T1,t,v),tp-q.tf,v2/1.25/(tp-q.tf)))
E_=pd.DataFrame(E_,columns=['eks_pys','ideaali_luettuun','mitattu_v','v2','v_lopussa','Tl','hid'],index=D.index); print(E_.describe(percentiles=[.05,.25,.5,.75,.95]).round(2).to_string()); print({c:round(mad(E_[c]),1) for c in E_.columns[:3]}); D=D.join(E_,rsuffix='_'); D.to_pickle('laki37.pkl')
b=D[(D.lop-D.tot).abs()>40]; print(len(b)); print(b[['T','tot','lop','uusi','v2','v_lopussa','Tl','jalj','mitattu_v','ideaali_luettuun']].round(2).head(12).to_string())
