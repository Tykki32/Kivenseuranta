"""Heittotaulukko hidastumismallin sovitukseen: kummankin pään kierre, täysi kulma (verkon oma suunta) ja nopeudet hetkittäin. python3 laki20b.py"""
import sys,pickle,json; sys.path[:0]=['colab','/home/claude/kivenseuranta/Netti_01_03']; import os,numpy as np,pandas as pd,kierreverkko as K
os.chdir('colab'); import suunta2 as Z,merkinnat as M; os.chdir('..')
w180=lambda x:(x+90)%180-90; W=dict(np.load('colab/suunta_paa.npz')); M0=Z.M0; EI=Z.EI; out=[]
for nimi,pk,td in(('ope','/tmp/ope7.pkl','kaikki_ope.pkl'),('testi','/tmp/lukittu7.pkl','kaikki_testi.pkl')):
    meta,t,Y,v,O=pickle.load(open(pk,'rb')); a=np.r_[0,np.cumsum([m['n'] for m in meta])]; al,c=M.lukemat(O['i7'][0].astype(np.float32)); r=pd.read_pickle(td).set_index('i')
    pos={}; 
    for i,m in enumerate(M0): pos.setdefault((m['peli'],str(m['h']),m['paa']),[]).append(i)
    lask={}; E={}; valk=[]; rj=np.random.default_rng(0)
    for i,m in enumerate(meta):
        k=(m['peli'],str(m['h']),m['paa']); n_=lask.get(k,0); lask[k]=n_+1; g=pos[k][n_]; assert M0[g]['n']==m['n']
        if i not in r.index: continue
        q=r.loc[i]
        if q.virhe or not q.varma: continue
        z=slice(a[i],a[i+1]); tt=t[z].astype(float); vv=np.maximum(v[z].astype(float),.1); s0=q.t_irti if q.t_irti is not None and np.isfinite(q.t_irti) else tt[0]; u=(c[z]>.7)&(tt>=s0)&(v[z]>.1)
        if q.paa=='f': u&=abs(tt-q.t_keski)<4
        if u.sum()<8: continue
        o=K.kierreradat(tt,vv,float(q.t_keski),np.array([float(q.omega_deg_s)]))[0]; x=al[z]; th=np.degrees(np.angle(np.exp(2j*np.radians(x-o))[u].mean())/2)
        for _ in range(4): th+=np.median(w180(x-o-th)[u])
        e=w180(x-o-th); k_=np.nonzero(u&(abs(e)<12))[0]
        if len(k_)<8: continue
        j=k_[-5] if q.paa=='n' else k_[4]; near=abs(tt[k_]-tt[j])<.5; kor=float(np.median(e[k_][near])) if near.sum()>=4 else 0.; w=k_[np.linspace(0,len(k_)-1,min(12,len(k_))).round().astype(int)]
        E[i]=dict(aineisto=nimi,peli=m['peli'],h=str(m['h']),paa=m['paa'],vari=m['vari'],c=m.get('c'),om=float(q.omega_deg_s),sd=float(q.omega_sd_deg_s),tk=float(q.t_keski),ta=float(tt[j]),th=float((o+th)[j]+kor),va=float(vv[j]),vk=float(np.interp(q.t_keski,tt,vv)),Ya=float(Y[z][j]),t=tt,v=vv,al=x.astype(np.float32),c_=c[z].astype(np.float32),k=k_,jaannos=float(np.median(abs(e[k_]))),f=(o+th)[w]); valk+=[(i,Z.aa[g]+x_) for x_ in w]
    I=np.array([x[1] for x in valk]); S=np.array([x[0] for x in valk]); print(nimi,len(E),'päätä, kuvia',len(I),flush=True)
    z=np.concatenate([Z.z60(W,Z.piirteet(I[b:b+4096])) for b in range(0,len(I),4096)]); F=np.concatenate([E[i]['f'] for i in dict.fromkeys(S)]); lo=Z.luku(z,F%360)
    for i in E: w=S==i; m=lo[w].mean(); E[i].update(lo=float(abs(m)),yks=float(((lo[w]>0)==(m>0)).mean()),th=E[i]['th']+180*(m<0)); E[i].pop('f'); out.append(E[i])
    print(nimi,'valmis',flush=True)
pd.DataFrame(out).to_pickle('laki20_paat.pkl')
