import pandas as pd,numpy as np,laki5 as L,arvio_yt as ay
G=[]
for n,yt in {**ay.YT,'Turku_5hqF':'5hqF4JGuYEo'}.items():
    t=L.parit(n,yt)
    if t is None: continue
    g=t[t.hyva&(t.vn*t.vf>0)&(t.torm.fillna(99)>1.5)&(abs(t.vn)>15)&(t.T_f>1)&(t.v2>.1)&(t.v1>t.v2)].copy(); g['peli']=n.split('_')[0] if n.endswith('_b') else n; g['r']=np.log(abs(g.vn/g.vf)); G.append(g)
A=pd.concat(G,ignore_index=True); P=A.peli.unique(); rng=np.random.default_rng(0); f=lambda x:L.sov([x.iv],x.r.values)[0]
D={p:A[A.peli==p] for p in P}; bo=[f(pd.concat([D[p] for p in rng.choice(P,len(P))])) for _ in range(300)]; c=pd.Series({p:f(D[p]) for p in P}); print('n',len(A),'pelejä',len(P),'C',round(f(A),4),'90 % (pelit arpoen)',np.percentile(bo,[5,95]).round(4),'pelien C: mediaani',c.median().round(4),'keskihajonta',c.std().round(4),c.min().round(4),c.max().round(4))
# pelikohtainen C ristiin (5 osaa) vs yhteinen C (muista peleistä)
e1=[];e2=[];e0=[]
for p in P:
    g=D[p]; k=rng.permutation(len(g))%5; o=f(A[A.peli!=p])
    for q in range(5): a,b=g[k!=q],g[k==q]; w=len(a)/(len(a)+10); cc=w*f(a)+(1-w)*o; e1+=list(b.r-cc*b.iv); e2+=list(b.r-o*b.iv); e0+=list(b.r-.021*b.dt)
for nm,e in (('vakio 2,1 %/s',e0),('yhteinen C',e2),('pelikohtainen C',e1)): e=np.array(e); print(nm,'häviö %.3f mediaani-itseisvirhe %.3f yli 25%% %.1f %%'%(L.hub(e).mean(),np.median(abs(e)),100*np.mean(abs(e)>.25)))
print('vauhdin mukaan (jäännös mediaani):',A.assign(e=A.r-f(A)*A.iv,q=pd.cut(A.v1,[0,1.8,2.1,2.4,2.8,5])).groupby('q',observed=True).e.agg(['size','median']).round(3).to_dict())
c.to_pickle('C_peleittain.pkl'); A.to_pickle('laki_parit_kaikki.pkl')
