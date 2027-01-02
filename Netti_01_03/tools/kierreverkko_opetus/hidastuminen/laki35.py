import numpy as np,pandas as pd,laki33 as H,laki31 as J,laki20 as L; from scipy.optimize import minimize
b=-J.kauko(np.r_[np.log([.57,.0157]),1.],0,H.I)[:,0].sum(); R=J.R; mad=lambda e:1.4826*np.median(abs(e-np.median(e)))
for q in(.8,.85,.9,.95,1.,1.05):
    for wk in(.1,1.):
        def g(x): return 1e9 if abs(x).max()>40 else -H.e2e('(A+Bw)v^-q',np.r_[x[:2],q],np.r_[x[2:],0,0])[0].sum()+.5*((x[2:6]-np.log([.13,8.,2.,.7]))**2/.5**2).sum()+wk*J.kauko(np.r_[x[:2],q],0,H.I)[:,0].sum()
        x=np.r_[np.log([.62,.0128]),J.NU]; x=minimize(g,x,method='Nelder-Mead',options=dict(maxfev=260,xatol=.003,fatol=.3,adaptive=True,initial_simplex=x+np.r_[np.zeros((1,8)),np.diag([.08,.08,.1,.2,.2,.3,2,2])])).x; l,e0,e1=H.e2e('(A+Bw)v^-q',np.r_[x[:2],q],np.r_[x[2:],0,0]); k=-J.kauko(np.r_[x[:2],q],0,H.I)[:,0].sum()-b
        v=R.v2.values; print('q %.2f paino %.1f A %.3f B %.4f tau %.3f sp %.1f sq %.2f | päästä päähän %.1f sarjat %+.0f |'%(q,wk,*np.exp(x[:5]),l.sum(),k),' '.join('%s: %+.1f°/%+.2f'%(n,np.median(e0[m]),np.median(e1[m])) for n,m in(('kaikki',v>0),('<.9',v<.9),('.9-1.4',(v>=.9)&(v<1.4)),('>1.4',v>=1.4))),'hajonta %.1f° %.2f'%(mad(e0),mad(e1)),flush=True)
