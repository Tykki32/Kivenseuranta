import numpy as np,pandas as pd,pickle
P=['01','02','04','05','06','07','08','11','12','Ahrenberg','03','09','03_b','09_b']; T=[]
for f in P: t=pd.read_pickle(f'sopu_{f}_gF.pkl'); t['iv']=t.law/(.0184 if f in('03','09') else .022); t['osa']=f; t['p']=f.split('_')[0]; T.append(t)
t=pd.concat(T,ignore_index=True); t=t[t.kn.notna()&t.kf.notna()&(t.torm>1.5)&t.vn.notna()].copy()
import vari
kivi={}; W={}
for f in P:
    for s in pickle.load(open(f'S_{f}_gF.pkl','rb')):
        kivi[f,s['h'],s['paa']]=not(s['vari']=='punainen' and np.percentile(vari.osuus(s['K'],'punainen'),90)<.13); W[f,s['h'],s['paa']]=(s['nw'],s['n'],s['T'],s['v'],float(np.mean(s['luot']>.5)),s['sid'],s['t'][0],s['hog1'])
for k,i in (('nw',0),('n_',1),('T',2),('vauhti_',3),('luo',4)):
    for q in 'nf': t[k+q]=[W[a,h,q][i] for a,h in zip(t.osa,t.h)]
t['kivi']=[kivi[a,h,'n'] and kivi[a,h,'f'] for a,h in zip(t.osa,t.h)]
C=pd.read_pickle('C_peleittain.pkl'); print(C.round(3).to_dict())
def virhe(x,law): e=np.log(abs(x.vn/x.vf))-law; return e.where(x.vn*x.vf>0,np.inf)
t['e0']=virhe(t,.0246*t.iv); t['e1']=virhe(t,t.p.map(C).fillna(.0246)*t.iv)
f=lambda e:'%4d/%4d = %4.1f %%'%((abs(e)>.25).sum(),len(e),100*(abs(e)>.25).mean())
print('lähtö',f(t.e0)); a=t[t.kivi]; print('ei väärää kohdetta',f(a.e0)); print('+ pelikohtainen laki',f(a.e1)); b=a[a.hyva]; print('+ hyväksytyt',f(b.e1),'hylätyt',f(a[~a.hyva].e1))
b=b.copy(); b['om']=np.maximum(abs(b.vf),1); b['q']=pd.cut(abs(b.vn),[0,20,35,60,100,400]); print(b.groupby('q',observed=True).agg(n=('e1','size'),yli=('e1',lambda v:round((abs(v)>.25).mean(),3)),abse=('e1',lambda v:round(np.median(abs(v)),3))).to_string())
d=abs(b.vn)-abs(b.vf)*np.exp(b.p.map(C).fillna(.0246)*b.iv); b['dabs']=np.where(b.vn*b.vf>0,abs(d),999); print('abs ero °/s mediaani, p80, p90, p95',np.percentile(b.dabs,[50,80,90,95]).round(1)); print('yli 25 % JA yli 8 °/s',((abs(b.e1)>.25)&(b.dabs>8)).mean().round(3))
x=b[(abs(b.e1)>.25)&(b.dabs>8)]; print(len(x)); print(x.groupby('p').size().to_dict()); print(x[['osa','h','vari','vn','vf','kn','kf','iv','e1','med_n','med_f','inl_f','luof','Tn','Tf','nwn','nwf','torm','ristir']].round(2).sort_values('e1',key=abs).to_string(max_rows=130))
t.to_pickle('budjetti.pkl')
