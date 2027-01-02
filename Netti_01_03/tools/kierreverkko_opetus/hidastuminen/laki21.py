import sys,numpy as np,pandas as pd,laki20 as L; from multiprocessing import Pool
R=pd.read_pickle('laki20_heitot.pkl'); R['g']=R.peli.str.replace('_b$','',regex=True); G=L.verkko(R); gs=np.array(sorted(R.g.unique())); np.random.default_rng(1).shuffle(gs); fold={g:i%5 for i,g in enumerate(gs)}; R['f']=R.g.map(fold)
L.LAIT['ABC']=(lambda w,v,x:(np.exp(x[0])+np.exp(x[1])*w/70)*v**-x[2]+np.exp(x[3])*(w/70)**2,[np.log(.57),np.log(1.1),.9,-4.])
L.LAIT['Cp_q_w']=(lambda w,v,x:np.exp(x[0])*(w/70)**x[1]*(v*v+(x[3]*w/70)**2)**(-x[2]/2),[np.log(1.46),.47,.74,.3])
def osa(G,m): return G[0][m],G[1][m],G[2],G[3]
def teht(a):
    n,k=a; m=(R.f!=k).values if k>=0 else np.ones(len(R),bool); x,ll,o=L.sovitus(n,R[m],osa(G,m)); 
    if k<0: return n,k,x,ll(x)
    q=~m; ll2,_=L.uskott(n,R[q],osa(G,q)); return n,k,x,ll2(x)
if __name__=='__main__':
    N=sys.argv[1:] or list(L.LAIT); 
    with Pool(2) as P: U=P.map(teht,[(n,k) for n in N for k in(-1,0,1,2,3,4)],chunksize=1)
    S={}
    for n in N:
        z=np.empty(len(R)); 
        for a,k,x,l in U:
            if a==n and k>=0: z[(R.f==k).values]=l
            if a==n and k<0: X=x;l0=l
        S[n]=z; m=len(L.LAIT[n][1]); print('%-10s koko %.1f | ristiin %.1f |'%(n,l0.sum(),z.sum()),np.round(X[:m],3),'tau %.3f sp %.1f sq %.2f se %.2f harha %.1f %.1f'%(*np.exp(X[m:m+4]),*X[m+4:]),flush=True)
    b=N[0]
    for n in N[1:]:
        d=pd.Series(S[n]-S[b]).groupby(R.g.values).sum(); r=np.random.default_rng(0); bs=[d.sample(len(d),replace=True,random_state=int(i)).sum() for i in r.integers(0,1e9,1000)]; print('%-10s - %s: %+.1f [%.1f, %.1f], parempi %d / %d pelissä'%(n,b,d.sum(),*np.percentile(bs,[5,95]),(d>0).sum(),len(d)))
    import pickle; pickle.dump((S,U),open('laki21.pkl','wb'))
