import sys; sys.path.insert(0,'/home/claude/kivenseuranta/Netti_01_03'); import numpy as np,pandas as pd,kierreverkko as K
def til(n,f,iv,nimi):
    s=np.sign(n)==np.sign(f); e=K.kierre_myohemmin(n,iv); al=np.maximum(e,.5); d=np.where(s,abs(e-abs(f)),e+abs(f)); y=(abs(np.log(al/abs(f)))>.25)|~s; print('%-26s n %3d  suunta eri %2d (%2.0f %%)  yli 25 %% %2.0f %%  yli 25 %% ja 8 °/s %2.0f %%  ero med %.1f °/s  r merkin kanssa %.2f'%(nimi,len(n),(~s).sum(),100*(~s).mean(),100*y.mean(),100*(y&(d>8)).mean(),np.median(d),np.corrcoef(np.sign(n)*e,f)[0,1]))
if __name__=='__main__':
    R=pd.read_pickle('uusi_tulos.pkl'); g=R[R.koodi_n.notna()&R.verkko_n.notna()]; to=g.torm.notna()
    for nm,x in(('kaikki',g),('ei törmäystä',g[~to]),('verkko varma molemmissa',g[g.verkko_ok]),('koodi varma molemmissa',g[g.koodi_ok])):
        print('--',nm); 
        if len(x)>2: til(x.koodi_n.values,x.koodi_f.values,x.koodi_iv.values,'koodi'); til(x.verkko_n.values,x.verkko_f.values,x.verkko_iv.values,'verkko')
    print('sama suunta koodi/verkko heittopäässä',(np.sign(g.koodi_n)==np.sign(g.verkko_n)).mean().round(2),'kaukopäässä',(np.sign(g.koodi_f)==np.sign(g.verkko_f)).mean().round(2))
    print('kierre med |°/s|: koodi lähi/kauko',g.koodi_n.abs().median().round(),g.koodi_f.abs().median().round(),'verkko',g.verkko_n.abs().median().round(),g.verkko_f.abs().median().round(),'| verkko varma lähi+kauko',int(g.verkko_ok.sum()),'koodi',int(g.koodi_ok.sum()))
    h=R[R.hh.between(6,20)]; a,b=h[h.puoli=='vasen'].hh,h[h.puoli=='oikea'].hh; print('hog-hog: vasemmalta',len(a),a.median(),'oikealta',len(b),b.median())
    for lo,hi in((0,3000),(3000,6000),(6000,9600)): q=h[h.hog1.between(lo,hi)]; print('  ',lo,hi,{p:(len(x),round(x.hh.median(),1)) for p,x in q.groupby('puoli')})
