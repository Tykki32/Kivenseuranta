import numpy as np,pandas as pd,laki20 as L
R=pd.read_pickle('laki20_heitot.pkl'); R['g']=R.peli.str.replace('_b$','',regex=True); G=L.verkko(R); z=np.load('laki25.npz'); K=z['K']; f,_=L.LAIT['nyky']; x,ll,o=L.sovitus('nyky',R,G); nu=x[2:]; van=np.r_[np.log([.57,.0157]),nu]; 
med=lambda e:np.median(e); se=lambda e:1.25*1.48*med(abs(e-med(e)))/len(e)**.5
W={'vanha':L.aja(f,van[:2],R.on.values,np.ones(len(R)),G),'uusi':L.aja(f,x[:2],R.on.values,np.ones(len(R)),G),'mitt.suht':L.aja(L.LAIT['suht'][0],np.array([-3.749]),R.on.values,np.ones(len(R)),G)}
print('log-uskottavuus vanhat vakiot %.1f, uudet %.1f'%(ll(van).sum(),ll(x).sum()))
m0=(R.on+R.of)/2
for nm,b,br in(('keskikierre °/s',m0,[0,25,40,55,70,90,120,400]),('loppuvauhti m/s',R.v2,[0,.7,.9,1.1,1.4,1.8,4]),('aika s',R['T'],[0,9,11,13,15,35])):
    print('\n'+nm); q=pd.cut(b,br)
    for k,i in R.groupby(q,observed=True).groups.items():
        p=R.index.get_indexer(i); u=[ '%s: kiertymä %+6.1f°, loppukierre %+5.2f'%(n,med(L.w360(R.phi.values-a[0])[p]),med((R.of.values-a[1])[p])) for n,a in W.items()]; print('%-16s n %4d ±%.1f° ±%.2f | '%(k,len(p),se(L.w360(R.phi.values-W['uusi'][0])[p]),se((R.of.values-W['uusi'][1])[p])),' | '.join(u))
# ryhmäkohtainen hidastumiskerroin samoilla vakioilla (jääkerroin mukana)
Kg=np.exp(np.arange(-.5,.51,.025)); T=np.array([L.uskott('nyky',R,G,K=K*k)[0](x) for k in Kg]); 
def ker(m): l=T[:,m].sum(1); l=l-l.max(); w=np.exp(l); w/=w.sum(); a=(w*np.log(Kg)).sum(); return np.exp(a),np.sqrt((w*(np.log(Kg)-a)**2).sum())
t_=pd.Series(R.tn); jar=R.tn-R.groupby('peli').tn.transform('min'); print('\nhidastumiskerroin ryhmittäin (1 = sama kuin muilla)')
for nm,g in(('suunta',R.s),('halli',R.peli.str.startswith('Turku')),('väri',R.vari),('pelin vaihe, h',pd.cut(jar/3600,[-1,.5,1,1.5,2,4])),('kesto s',pd.cut(R['T'],[0,11,13.5,35]))):
    print(nm,{str(k):'%.3f ± %.3f (%d)'%(*ker((g==k).values),(g==k).sum()) for k in g.dropna().unique()} if nm!='pelin vaihe, h' and nm!='kesto s' else {str(k):'%.3f ± %.3f (%d)'%(*ker((g==k).values),(g==k).sum()) for k in g.cat.categories})
# heittopään kierteen todellinen virhe: kiertymästä ja kaukopäästä taaksepäin laskettu kierre vs mitattu
w=R.on.values.copy()
for _ in range(12): a=L.aja(f,x[:2],w,np.ones(len(R)),G); d=L.w360(R.phi.values-a[0]); b=(L.aja(f,x[:2],w+.5,np.ones(len(R)),G)[0]-a[0])/.5; w=np.maximum(w+d/b,1)
e=R.on.values-w; r=R.of.values-L.aja(f,x[:2],w,np.ones(len(R)),G)[1]; ok=abs(e)<12; print('\nheittopään mitattu kierre - kiertymästä laskettu: keskikohta %+.2f, hajonta %.2f °/s (ilmoitettu %.2f)'%(med(e),1.48*med(abs(e-med(e))),R.sn.median()),'| kaukopää: %+.2f, %.2f (ilmoitettu %.2f)'%(med(r),1.48*med(abs(r-med(r))),R.sf.median()),'korrelaatio %.2f'%np.corrcoef(e[ok],r[ok])[0,1]); e0=R.of.values-W['uusi'][1]; print('kaukopää heittopään kierteestä: %.2f'%(1.48*med(abs(e0-med(e0)))))
R['tulos_w']=w; R.to_pickle('laki27.pkl'); np.save('laki27_x.npy',x)
