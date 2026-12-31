"""Verkon kulmaharha b(θ) = luettu - tosi kulma. Kaukopää: pitkät sarjat (kiertävät yli 150 astetta), oma kiertorata. Heittopää: kierre kaukopäästä hidastumislailla."""
import sys; sys.path[:0]=['/home/claude/tyo','/home/claude/tyo/app']
import numpy as np,pickle,kierreverkko as K
KUL=K.ku.KUL; B=np.arange(0,181,15.); r_=K.HIDASTUMINEN_A/K.HIDASTUMINEN_B
def ylos(f,iv): return (abs(f)+r_)*np.exp(K.HIDASTUMINEN_B*iv)-r_
def radat(Q):
    """Q: lista (t,p,Y,om,ref) ; palauttaa harhan. om = tosi kierre hetkellä ref."""
    b=np.zeros(12); X=[]
    for t,p,Y,om,ref in Q:
        lu=np.sort(p,1)[:,-7:].sum(1); g=lu>.5
        if g.sum()<10: continue
        v=K.vauhti(t,Y); x=K.kierreradat(t,v,ref,np.array([om]))[0]; X.append((x[g],KUL[p[g].argmax(1)]))
    for it in range(12):
        f=lambda th:np.interp(th%180,np.r_[B[:-1]+7.5-180,B[:-1]+7.5,B[:-1]+7.5+180],np.r_[b,b,b]); R=[];T=[]
        for x,a in X:
            c=np.angle(np.exp(2j*np.radians(a-x)).mean())/2; th=np.degrees(c)+x
            for _ in range(3): r=(a-f(th)-th+90)%180-90; th=th+np.median(r)
            r=(a-th+90)%180-90; ok=abs(r)<30; R.append(r[ok]); T.append(th[ok]%180)
        R_,T_=np.concatenate(R),np.concatenate(T); i=np.digitize(T_,B)-1; b=np.array([np.median(R_[i==k]) if (i==k).sum()>15 else 0 for k in range(12)]); b-=b.mean()
    return b,[int((i==k).sum()) for k in range(12)],len(X)
def tulosta(n,Q):
    if len(Q)<8: print(n,'liian vähän',len(Q)); return
    b,c,k=radat(Q); print(f'{n:28s} sarjoja {k:3d} | '+' '.join('%3d:%+4.1f'%(a+7.5,x) for a,x in zip(B[:-1],b)),'| n min',min(c),flush=True); return b
if __name__=='__main__':
    for g in sys.argv[1].split(','):
        n,w=g.split(':')
        if n.startswith('Turku') or n=='U':
            import koe_alku as ka; O=ka.laske(w,n); t,A=ka.taulu(O,lambda s:s['t_irr']); D={k:(s['t'],s['p'],s['Y']) for k,s in O.items()}; M={k:dict(om=a['omega_deg_s'],ref=a['t_keski'],v=a['vauhti'],ok=a['varma']) for k,a in A.items() if 'virhe' not in a}; ali={k:(O[k]['t']>=O[k]['t_irr']) for k in O if k[1]=='n'}
        else:
            P=pickle.load(open(f'p2_{n}_{w}.pkl','rb')); R=pickle.load(open(f'mitta2_{n}_{w}.pkl','rb')); D={k:(x[1][x[2]],x[0].astype(np.float32),x[3][x[2]]) for k,x in P.items()}; M=R; ali={}
        Qf=[(D[k][0],D[k][1],D[k][2],M[k]['om'],M[k]['ref']) for k in M if k[1]=='f' and M[k]['ok'] and abs(M[k]['om'])*(D[k][0][-1]-D[k][0][0])>200]; tulosta(g+' kauko',Qf)
        Qn=[]
        for k in M:
            f=(k[0],'f')
            if k[1]!='n' or f not in M or not M[f]['ok'] or np.sign(M[k]['om'])!=np.sign(M[f]['om']): continue
            a,b=M[k],M[f]; dt=b['ref']-a['ref']; iv=np.log(a['v']/b['v'])/((a['v']-b['v'])/dt) if abs(a['v']-b['v'])>.05 else dt/a['v']; m=ali.get(k,np.ones(len(D[k][0]),bool))
            if m.sum()>=10: Qn.append((D[k][0][m],D[k][1][m],D[k][2][m],np.sign(b['om'])*ylos(b['om'],iv),a['ref']))
        tulosta(g+' lähi',Qn)
