from valmis import *
from scipy.optimize import least_squares
K0,SK=.021,.015
def sov(on,sn,of,sf,xn,xf,T):  # ajat hog1:sta; palauttaa k,N,sigN (ohjelman yhdista)
    A=np.array([[1,0],[1,-(xf-xn)],[0,1.]]); y=np.array([np.log(on),np.log(of),K0]); w=np.array([on/sn,of/sf,1/SK])
    C=np.linalg.inv((A*w[:,None]**2).T@A); a,k=C@((A*w[:,None]**2).T@y); k_=max(k,1e-4)
    f=lambda a,k:np.exp(a)/360/k*(np.exp(-k*(0-xn))-np.exp(-k*(T-xn)))
    J=np.array([(f(a+1e-3,k_)-f(a-1e-3,k_))/2e-3,(f(a,k_+1e-4)-f(a,max(k_-1e-4,1e-5)))/2e-4]); return k,f(a,k_),np.sqrt(max(J@C@J,0))
def tee():
    d=data(); m=(d.kierre_lahde.isin(['kaksi mittausta','ristiriita']))&d.omega_deg_s.notna()&d.omega_kauko_deg_s.notna()&d.hog2_s.notna()&d.nopeus_hog2_cm_s.notna()&((d.hog2_s-d.hog1_s-d.hog_hog_s).abs()<.3)
    e=d[m].copy(); e=e[np.sign(e.omega_deg_s)==np.sign(e.omega_kauko_deg_s)]
    v2=e.nopeus_hog2_cm_s/100; pys=(e.pysahtyi_s-e.hog2_s); a=np.where(pys.notna()&(pys>1),v2/pys.clip(lower=1),.09); a=np.clip(a,.04,.25)
    disc=v2**2-2*a*4.9; t49=np.where(disc>0,(v2-np.sqrt(disc.clip(lower=0)))/a,v2/a)
    tend=np.minimum(np.minimum(t49,8.5),np.where(e.tormays_s.notna(),(e.tormays_s-e.hog2_s).clip(lower=.5),99)); tst=-.8/np.clip(v2,.3,None)
    e['mf0']=(tst+tend)/2; e['ikk']=tend-tst; e['yl']=t49<np.where(pys.notna(),pys,99)
    R=[]
    for r in e.itertuples():
        on,of=abs(r.omega_deg_s),abs(r.omega_kauko_deg_s); sn=max(4,r.omega_sd_deg_s); T=r.hog_hog_s
        if on<3 or of<3 or not np.isfinite(sn) or r.kierre_lahde=='ristiriita': R.append((0,T+r.mf0,np.nan,np.nan)); continue
        def res(p):
            k,N,s=sov(on,sn,of,4+np.exp(p[2]),p[0],T+p[1],T)
            return [(k-r.kierre_vaimeneminen_1_s)/.0004,(N-abs(r.kierre))/.004,(s-r.kierre_sigma)/.004,(p[0]+.02)/.28,(p[1]-r.mf0)/1.0,(p[2]-0)/2.5]
        best=None
        for g in (-3,1,3):
            q=least_squares(res,[-.02,r.mf0,g],method='lm',max_nfev=200)
            if best is None or q.cost<best.cost: best=q
        R.append((best.x[0],T+best.x[1],4+np.exp(best.x[2]),best.cost))
    e[['xn','xf','sf','cost']]=R; e['on']=e.omega_deg_s.abs(); e['of']=e.omega_kauko_deg_s.abs(); e['sn']=e.omega_sd_deg_s.clip(lower=4); e['dt']=e.xf-e.xn
    return e
if __name__=='__main__':
    e=tee(); e.to_pickle('parit.pkl'); print(len(e)); g=e[e.cost<4]; print('hyva ratkaisu',len(g))
    print('tn',g.xn.describe().round(2).to_dict()); print('tf-hog2',(g.xf-g.hog_hog_s).describe().round(2).to_dict()); print('poikkeama kinem.',((g.xf-g.hog_hog_s)-g.mf0).describe().round(2).to_dict()); print('sf',g.sf.describe().round(1).to_dict())
