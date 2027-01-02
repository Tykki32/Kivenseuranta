"""Jääkohtainen hidastuminen: kerroin K pelille. Ristiintarkistus pelin sisällä (parilliset heitot -> parittomat ja päinvastoin)"""
import numpy as np,pandas as pd,laki20 as L
R=pd.read_pickle('laki20_heitot.pkl'); R['g']=R.peli.str.replace('_b$','',regex=True); G=L.verkko(R); n='nyky'
Kg=np.arange(.5,1.61,.05); x=None; K=np.ones(len(R)); pr=.15
for it in range(4):                                     # vuorotellen yhteinen laki ja pelien kertoimet
    x,_,_=L.sovitus(n,R,G,x0=None if x is None else x[:2],nuis=None if x is None else x[2:],K=K); ll,_=L.uskott(n,R,G); T=np.array([L.uskott(n,R,G,K=k)[0](x) for k in Kg]); P=pd.DataFrame(T.T,columns=Kg).groupby(R.g.values).sum(); ln=np.log(Kg)
    post=np.exp((P-.5*(ln/pr)**2).sub((P-.5*(ln/pr)**2).max(1),axis=0)); post=post.div(post.sum(1),axis=0); m=(post*ln).sum(1); s=np.sqrt((post*ln**2).sum(1)-m**2); pr=float(np.sqrt((m**2+s**2).mean())); K=np.exp(R.g.map(m).values); print('kierros',it,'A %.3f B %.4f tau %.3f sp %.1f sq %.2f se %.2f'%(*np.exp(x[:2]),*np.exp(x[2:6])),'pelien välinen hajonta %.3f'%pr,'ll %.1f'%L.uskott(n,R,G,K=K)[0](x).sum(),flush=True)
t=pd.DataFrame(dict(n=R.groupby('g').size(),K=np.exp(m),ala=np.exp(m-1.64*s),yla=np.exp(m+1.64*s))).sort_values('K'); print(t.round(2).to_string())
# ristiin
R['o']=R.groupby('g').cumcount()%2; gain=pd.Series(0.,index=t.index); 
for a in(0,1):
    u=(R.o==a).values; Pa=pd.DataFrame(T.T[u],columns=Kg).groupby(R.g.values[u]).sum()-.5*(ln/pr)**2; ps=np.exp(Pa.sub(Pa.max(1),axis=0)); ps=ps.div(ps.sum(1),axis=0); mk=(ps*ln).sum(1); k=np.exp(R.g[~u].map(mk).fillna(0).values); Gq=(G[0][~u],G[1][~u],G[2],G[3]); d=L.uskott(n,R[~u],Gq,K=k)[0](x)-L.uskott(n,R[~u],Gq)[0](x); gain=gain.add(pd.Series(d).groupby(R.g[~u].values).sum(),fill_value=0)
print('jääkohtainen kerroin toisesta puolikkaasta, parannus yhteensä %.1f'%gain.sum(),'| suurimmat',gain.sort_values().round(1).tail(6).to_dict(),'| huonoimmat',gain.sort_values().round(1).head(4).to_dict(),'| parempi',(gain>0).sum(),'/',len(gain)); t.to_pickle('laki25_jaat.pkl'); np.savez('laki25.npz',x=x,K=K)
