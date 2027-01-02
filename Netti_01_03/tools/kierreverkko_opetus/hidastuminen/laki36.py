"""Kierrosmäärän loppuosa (kaukopään mittauksesta lähes pysähtymiseen): nykyinen eksponentiaalinen lasku, nykyinen laki ja uusi laki vs kuvista luettu kiertymä. Vain sarjat, joissa kivi lähes pysähtyy näkyvissä."""
import numpy as np,pandas as pd,laki31 as J
R=pd.read_pickle('laki20_heitot.pkl').drop_duplicates(['peli','h']).set_index(['peli','h']); out=[]
for i,s in enumerate(J.S):
    p,h,t,v,al,g,om,tk,_=s
    if (p,h) not in R.index: continue
    r=R.loc[(p,h)]; e=np.nonzero(g)[0]
    if v[e[-1]]>.3 or t[e[-1]]-tk<1.5: continue
    sg=np.sign(om); x=np.array([np.log(.64),np.log(.0128),.9]); y=J.kauko(x,0,np.array([i]),.5)[0]; A=np.empty(len(t)); i0=J.i0[i]; J.rata(t,v,i0,y[1],np.exp(y[2]),x,0,A); th=sg*A; c=np.angle(np.exp(2j*np.radians(al-th))[g].mean())/2; res=(al-th-np.degrees(c)+90)%180-90
    if np.median(abs(res[g]))>4: continue
    k=e[-5:]; loppu=A[k].mean()+sg*np.median(res[k]); m=e[abs(e-i0).argsort()[:7]]; alku=A[m].mean()+sg*np.median(res[m]); tot=loppu-alku; T1,T0=t[k].mean(),t[m].mean(); w0=y[1]
    kx=max(np.log(r.on/r.of)/(r.tf-r.tn),0); eks=r.of*(np.exp(-kx*(T0-tk))-np.exp(-kx*(T1-tk)))/max(kx,1e-6)
    d=dict(peli=p,h=h,T=T1-T0,tot=tot,eks=eks,vl=v[e[-1]])
    for n,z in(('vanha',(np.log(.57),np.log(.0157),1.)),('uusi',(np.log(.64),np.log(.0128),.9)),('q85',(np.log(.64),np.log(.0125),.85)),('q75',(np.log(.64),np.log(.0118),.75))): B=np.empty(len(t)); J.rata(t,v,i0,abs(r.of),1.,np.array(z),0,B); d[n]=np.interp(T1,t,B)-np.interp(T0,t,B)
    out.append(d)
D=pd.DataFrame(out); print(len(D),'sarjaa, kesto',D['T'].median().round(1),'s, kiertymä mediaani',D.tot.median().round(0),'°'); 
for n in('eks','vanha','uusi','q85','q75'): e=D[n]-D.tot; print('%-6s ero kuviin: mediaani %+.1f°, hajonta %.1f°, yli 45°: %.0f %%'%(n,e.median(),1.48*abs(e-e.median()).median(),100*(abs(e)>45).mean()))
D.to_pickle('laki36.pkl')
